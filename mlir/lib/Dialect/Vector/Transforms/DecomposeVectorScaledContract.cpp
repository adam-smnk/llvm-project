//===- DecomposeVectorScaledContract.cpp - Decompose scaled_contract ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements patterns decomposing vector.scaled_contract into
// standard vector operations. They serve as a generic fallback for targets
// without native scaled contraction support.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Utils/ScaledContractionUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"

using namespace mlir;
using namespace mlir::vector;

/// Returns the type in which scaled values are computed.
static FloatType getComputeType(ScaledContractionOp op) {
  return getScaledContractionComputeType(
      cast<FloatType>(getElementTypeOrSelf(op.getResultType())));
}

/// Converts the elements of a scalar or vector `value` to `elemType`. Integers
/// are signed.
static Value convertElementType(OpBuilder &b, Location loc, Value value,
                                Type elemType) {
  Type srcElemType = getElementTypeOrSelf(value);
  if (srcElemType == elemType)
    return value;
  Type dstType = elemType;
  if (auto vectorType = dyn_cast<VectorType>(value.getType()))
    dstType = vectorType.clone(elemType);
  if (isa<IntegerType>(srcElemType))
    return arith::SIToFPOp::create(b, loc, dstType, value);
  if (srcElemType.getIntOrFloatBitWidth() < elemType.getIntOrFloatBitWidth())
    return arith::ExtFOp::create(b, loc, dstType, value,
                                 arith::FastMathFlagsAttr{});
  return arith::TruncFOp::create(b, loc, dstType, value);
}

/// Reshapes `value` into `shape`. An empty shape yields a scalar.
static Value reshape(OpBuilder &b, Location loc, Value value,
                     ArrayRef<int64_t> shape) {
  auto vectorType = dyn_cast<VectorType>(value.getType());
  if (!vectorType || (vectorType.getShape() == shape && !shape.empty()))
    return value;
  if (shape.empty())
    return vector::ExtractOp::create(
        b, loc, value, SmallVector<int64_t>(vectorType.getRank(), 0));
  return vector::ShapeCastOp::create(
      b, loc, VectorType::get(shape, vectorType.getElementType()), value);
}

/// Broadcasts `value` indexed by `map` to `targetShape` indexed by `targetMap`.
/// All results of `map` must be results of `targetMap`.
static Value broadcastToLayout(OpBuilder &b, Location loc, Value value,
                               AffineMap map, AffineMap targetMap,
                               ArrayRef<int64_t> targetShape) {
  if (targetShape.empty())
    return value;
  auto targetType = VectorType::get(targetShape, getElementTypeOrSelf(value));
  if (map.getNumResults() == 0)
    return vector::BroadcastOp::create(b, loc, targetType, value);

  SmallVector<int64_t> targetPositions;
  for (AffineExpr expr : map.getResults())
    targetPositions.push_back(*targetMap.getResultPosition(expr));
  SmallVector<int64_t> perm =
      llvm::to_vector(llvm::seq<int64_t>(map.getNumResults()));
  llvm::sort(perm, [&](int64_t lhs, int64_t rhs) {
    return targetPositions[lhs] < targetPositions[rhs];
  });
  if (!llvm::is_sorted(targetPositions))
    value = vector::TransposeOp::create(b, loc, value, perm);

  SmallVector<int64_t> unitShape(targetShape.size(), 1);
  for (int64_t pos : targetPositions)
    unitShape[pos] = targetShape[pos];
  value = reshape(b, loc, value, unitShape);
  if (value.getType() == targetType)
    return value;
  return vector::BroadcastOp::create(b, loc, targetType, value);
}

/// Returns the shape indexed by the results of a projected permutation `map`.
static SmallVector<int64_t> getResultShape(AffineMap map,
                                           ArrayRef<int64_t> dimSizes) {
  return llvm::map_to_vector(map.getResults(), [&](AffineExpr expr) {
    return dimSizes[cast<AffineDimExpr>(expr).getPosition()];
  });
}

/// Returns a vector type of `shape`, or `elemType` for an empty shape.
static Type getShapedType(ArrayRef<int64_t> shape, Type elemType) {
  if (shape.empty())
    return elemType;
  return VectorType::get(shape, elemType);
}

namespace {
/// Iteration space of a scaled contraction with block scaled dims expanded at
/// scaling block boundaries, where all operand maps are projected permutations.
struct BlockedIterationSpace {
  SmallVector<int64_t> dimSizes;
  /// Indexing maps of the op's operands in the new iteration space.
  SmallVector<AffineMap> maps;
  /// Indexing map of the contraction's partial results.
  AffineMap partialResultsMap;
  /// Whether each dim is contracted within scaling blocks.
  SmallVector<bool> isContracted;
};
} // namespace

static FailureOr<BlockedIterationSpace>
expandBlockScaledDims(ScaledContractionOp op) {
  SmallVector<bool> isReduction =
      llvm::map_to_vector(op.getIteratorTypesArray(), [](IteratorType t) {
        return t == IteratorType::reduction;
      });
  SmallVector<int64_t> loopRanges = op.getStaticLoopRanges();
  SmallVector<unsigned> scales =
      llvm::map_to_vector(op.getScaleOperands(), [](OpOperand *scale) {
        return scale->getOperandNumber();
      });
  FailureOr<ScaledContractionExpansion> expansion = expandScaledContraction(
      op.getIndexingMapsArray(), scales, op.getAccMutable().getOperandNumber(),
      isReduction, loopRanges, SmallVector<bool>(isReduction.size(), true));
  if (failed(expansion))
    return failure();

  BlockedIterationSpace space;
  for (auto [dim, expandedShape] : llvm::enumerate(expansion->expandedShapes)) {
    if (expandedShape.empty())
      space.dimSizes.push_back(loopRanges[dim]);
    else
      llvm::append_range(space.dimSizes, expandedShape);
  }
  // Vectors are reshaped rather than indexed, so the unit dim of a uniform
  // scale indexed by a constant is dropped.
  for (AffineMap map : expansion->maps) {
    SmallVector<AffineExpr> results;
    for (AffineExpr expr : map.getResults()) {
      if (isa<AffineConstantExpr>(expr))
        continue;
      // Block scaled parallel dims which cannot be expanded are not supported.
      if (!isa<AffineDimExpr>(expr))
        return failure();
      results.push_back(expr);
    }
    space.maps.push_back(
        AffineMap::get(map.getNumDims(), 0, results, op.getContext()));
  }
  space.partialResultsMap = expansion->partialResultsMap;
  space.isContracted = std::move(expansion->isContracted);
  return space;
}

namespace {
/// Decomposes a scaled contraction following the OCP Microscaling dot product
/// definition:
///
/// 1. Block scaled dims are expanded at scaling block boundaries, e.g., `k`
///    with scale map `k floordiv 32` is expanded into `(ko, kb)`.
/// 2. The unscaled inputs are contracted over the reduction dims not used by
///    scales, e.g., `kb`:
///      T = SUM(A * B)
/// 3. The partial results are scaled and reduced over the remaining reduction
///    dims, e.g., `ko`, into the accumulator:
///      D = SUM(T * scale_A * scale_B) + C
///
/// Preserves a low-precision contraction which can be lowered separately to
/// efficient hardware instructions.
struct DecomposeScaledContractByBlocks
    : public OpRewritePattern<ScaledContractionOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ScaledContractionOp op,
                                PatternRewriter &rewriter) const override {
    FailureOr<BlockedIterationSpace> space = expandBlockScaledDims(op);
    if (failed(space))
      return rewriter.notifyMatchFailure(
          op, "cannot expand block scaled dims or no dims to contract");
    ArrayRef<int64_t> dimSizes = space->dimSizes;
    AffineMap lhsMap = space->maps[op.getLhsMutable().getOperandNumber()];
    AffineMap rhsMap = space->maps[op.getRhsMutable().getOperandNumber()];
    AffineMap accMap = space->maps[op.getAccMutable().getOperandNumber()];
    SmallVector<AffineMap> scaleMaps = {
        space->maps[op.getLhsScaleMutable().getOperandNumber()],
        space->maps[op.getRhsScaleMutable().getOperandNumber()]};

    MLIRContext *ctx = op.getContext();
    SmallVector<Attribute> contractIteratorTypes =
        llvm::map_to_vector(space->isContracted, [&](bool isContracted) {
          return cast<Attribute>(IteratorTypeAttr::get(
              ctx,
              isContracted ? IteratorType::reduction : IteratorType::parallel));
        });
    AffineMap partialMap = space->partialResultsMap;
    SmallVector<int64_t> partialShape = getResultShape(partialMap, dimSizes);

    Location loc = op.getLoc();
    Type lhsElemType = op.getLhsType().getElementType();
    Type rhsElemType = op.getRhsType().getElementType();
    FloatType computeType = getComputeType(op);
    arith::FastMathFlags fastMath = op.getFastmath();
    arith::FastMathFlagsAttr fastMathAttr = op.getFastmathAttr();
    // Narrow integers are accumulated in i32.
    auto intType = dyn_cast<IntegerType>(lhsElemType);
    bool isNarrowInt = intType && intType.getWidth() <= 8;
    Type partialElemType =
        isNarrowInt ? cast<Type>(rewriter.getI32Type()) : computeType;

    Value lhs =
        reshape(rewriter, loc, op.getLhs(), getResultShape(lhsMap, dimSizes));
    Value rhs =
        reshape(rewriter, loc, op.getRhs(), getResultShape(rhsMap, dimSizes));
    // vector.contract requires inputs of the same type and only promotes
    // integers to wider integers.
    if (lhsElemType != rhsElemType || (intType && !isNarrowInt)) {
      lhs = convertElementType(rewriter, loc, lhs, partialElemType);
      rhs = convertElementType(rewriter, loc, rhs, partialElemType);
    }
    Type partialType = getShapedType(partialShape, partialElemType);
    Value zero = arith::ConstantOp::create(rewriter, loc, partialType,
                                           rewriter.getZeroAttr(partialType));
    Value partial = vector::ContractionOp::create(
        rewriter, loc, lhs, rhs, zero,
        rewriter.getAffineMapArrayAttr({lhsMap, rhsMap, partialMap}),
        rewriter.getArrayAttr(contractIteratorTypes), CombiningKind::ADD,
        isNarrowInt ? arith::FastMathFlags::none : fastMath);

    Value scaled = convertElementType(rewriter, loc, partial, computeType);
    for (auto [scale, scaleMap] :
         llvm::zip_equal(op.getScaleOperands(), scaleMaps)) {
      Value scaleValue = reshape(rewriter, loc, scale->get(),
                                 getResultShape(scaleMap, dimSizes));
      scaleValue = convertElementType(rewriter, loc, scaleValue, computeType);
      scaleValue = broadcastToLayout(rewriter, loc, scaleValue, scaleMap,
                                     partialMap, partialShape);
      scaled = arith::MulFOp::create(rewriter, loc, scaled, scaleValue,
                                     fastMathAttr);
    }

    // Accumulate in the compute type such that the result is rounded once.
    SmallVector<int64_t> accShape = getResultShape(accMap, dimSizes);
    Value acc = reshape(rewriter, loc, op.getAcc(), accShape);
    Type resElemType = getElementTypeOrSelf(op.getResultType());
    SmallVector<bool> reductionMask(partialShape.size(), false);
    std::fill(reductionMask.begin() + accShape.size(), reductionMask.end(),
              true);
    Value result;
    if (accShape.size() == partialShape.size()) {
      result = arith::AddFOp::create(
          rewriter, loc, convertElementType(rewriter, loc, acc, computeType),
          scaled, fastMathAttr);
    } else if (resElemType == computeType) {
      result = vector::MultiDimReductionOp::create(
          rewriter, loc, scaled, acc, reductionMask, CombiningKind::ADD,
          fastMath);
    } else {
      Type sumType = getShapedType(accShape, computeType);
      Value sumInit = arith::ConstantOp::create(rewriter, loc, sumType,
                                                rewriter.getZeroAttr(sumType));
      Value sum = vector::MultiDimReductionOp::create(
          rewriter, loc, scaled, sumInit, reductionMask, CombiningKind::ADD,
          fastMath);
      result = arith::AddFOp::create(
          rewriter, loc, convertElementType(rewriter, loc, acc, computeType),
          sum, fastMathAttr);
    }
    result = convertElementType(rewriter, loc, result, resElemType);
    if (result.getType() != op.getResultType()) {
      if (isa<VectorType>(result.getType()))
        result = vector::ShapeCastOp::create(rewriter, loc, op.getResultType(),
                                             result);
      else
        result = vector::BroadcastOp::create(rewriter, loc, op.getResultType(),
                                             result);
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// Decomposes a scaled contraction into scaling of the inputs followed by a
/// contraction of the scaled inputs in the compute type:
///
///   D = SUM((A * scale_A) * (B * scale_B)) + C
///
/// Applies to all scaling schemes, e.g., when every element along a reduction
/// dim has its own scale, and thus, it serves as a fallback.
struct DecomposeScaledContractByPrescaling
    : public OpRewritePattern<ScaledContractionOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ScaledContractionOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    FloatType computeType = getComputeType(op);
    // Default flags are unset as `arith.scaling_extf` would print them.
    arith::FastMathFlagsAttr fastMathAttr;
    if (op.getFastmath() != arith::FastMathFlags::none)
      fastMathAttr = op.getFastmathAttr();
    SmallVector<Value> scaledInputs;
    for (auto [data, scale] :
         llvm::zip_equal(op.getDataOperands(), op.getScaleOperands())) {
      auto dataType = cast<VectorType>(data->get().getType());
      auto dataElemType = dyn_cast<FloatType>(dataType.getElementType());
      // A scaling extension reduces its scale to f8E8M0, so it is used only
      // for scales of that type.
      bool useScalingExtF =
          dataElemType && dataElemType.getWidth() < computeType.getWidth() &&
          isa<Float8E8M0FNUType>(getElementTypeOrSelf(scale->get()));
      Value scaleValue = scale->get();
      if (!useScalingExtF)
        scaleValue = convertElementType(rewriter, loc, scaleValue, computeType);
      scaleValue = expandScale(rewriter, loc, scaleValue,
                               op.getMatchingIndexingMap(scale),
                               op.getMatchingIndexingMap(data),
                               dataType.getShape());
      // Blocks are kept in separate dims such that lowerings of
      // `arith.scaling_extf` can infer the block size.
      auto blockedType = cast<VectorType>(scaleValue.getType());
      Value dataValue =
          reshape(rewriter, loc, data->get(), blockedType.getShape());
      Value scaled;
      if (useScalingExtF) {
        scaled = arith::ScalingExtFOp::create(
            rewriter, loc, blockedType.clone(computeType), dataValue,
            scaleValue, fastMathAttr);
      } else {
        dataValue = convertElementType(rewriter, loc, dataValue, computeType);
        scaled = arith::MulFOp::create(rewriter, loc, dataValue, scaleValue,
                                       fastMathAttr);
      }
      scaledInputs.push_back(
          reshape(rewriter, loc, scaled, dataType.getShape()));
    }

    SmallVector<AffineMap> maps = op.getIndexingMapsArray();
    Value acc = convertElementType(rewriter, loc, op.getAcc(), computeType);
    Value result = vector::ContractionOp::create(
        rewriter, loc, scaledInputs[0], scaledInputs[1], acc,
        rewriter.getAffineMapArrayAttr(
            {maps[op.getLhsMutable().getOperandNumber()],
             maps[op.getRhsMutable().getOperandNumber()],
             maps[op.getAccMutable().getOperandNumber()]}),
        op.getIteratorTypes(), CombiningKind::ADD, op.getFastmath());
    result = convertElementType(rewriter, loc, result,
                                getElementTypeOrSelf(op.getResultType()));
    rewriter.replaceOp(op, result);
    return success();
  }

private:
  /// Expands `scale` indexed by `scaleMap` to the layout of its data operand
  /// such that each data element is paired with its scale. Block scaled data
  /// dims are expanded into `(numBlocks, blockSize)`.
  static Value expandScale(OpBuilder &b, Location loc, Value scale,
                           AffineMap scaleMap, AffineMap dataMap,
                           ArrayRef<int64_t> dataShape) {
    Type scaleElemType = getElementTypeOrSelf(scale);
    if (scaleMap.getNumResults() == 0)
      return vector::BroadcastOp::create(
          b, loc, VectorType::get(dataShape, scaleElemType), scale);

    // Order the scale dims as in the data.
    SmallVector<std::tuple<int64_t, int64_t, int64_t>> dims;
    for (auto [pos, expr] : llvm::enumerate(scaleMap.getResults())) {
      auto [dim, blockSize] = *getScaleDimAndBlockSize(expr);
      int64_t dataPos =
          *dataMap.getResultPosition(getAffineDimExpr(dim, b.getContext()));
      dims.emplace_back(dataPos, pos, blockSize);
    }
    llvm::sort(dims);
    SmallVector<int64_t> perm =
        llvm::map_to_vector(dims, [](auto dim) { return std::get<1>(dim); });
    if (!llvm::is_sorted(perm))
      scale = vector::TransposeOp::create(b, loc, scale, perm);
    ArrayRef<int64_t> scaleShape = cast<VectorType>(scale.getType()).getShape();

    // Insert a unit dim for each scaled block and each dim without scales,
    // then broadcast the scales across these dims.
    SmallVector<int64_t> unitShape;
    SmallVector<int64_t> broadcastShape;
    auto *dimIt = dims.begin();
    for (auto [dataPos, dataSize] : llvm::enumerate(dataShape)) {
      if (dimIt == dims.end() ||
          std::get<0>(*dimIt) != static_cast<int64_t>(dataPos)) {
        unitShape.push_back(1);
        broadcastShape.push_back(dataSize);
        continue;
      }
      int64_t scaleSize = scaleShape[std::distance(dims.begin(), dimIt)];
      int64_t blockSize = std::get<2>(*dimIt);
      ++dimIt;
      if (blockSize == 1 || scaleSize == 1) {
        unitShape.push_back(scaleSize);
        broadcastShape.push_back(dataSize);
        continue;
      }
      unitShape.append({scaleSize, 1});
      broadcastShape.append({scaleSize, blockSize});
    }
    scale = reshape(b, loc, scale, unitShape);
    auto broadcastType = VectorType::get(broadcastShape, scaleElemType);
    if (scale.getType() != broadcastType)
      scale = vector::BroadcastOp::create(b, loc, broadcastType, scale);
    return scale;
  }
};
} // namespace

void mlir::vector::populateVectorScaledContractDecompositionPatterns(
    RewritePatternSet &patterns, PatternBenefit benefit) {
  patterns.add<DecomposeScaledContractByBlocks>(patterns.getContext(),
                                                benefit.getBenefit() + 1);
  patterns.add<DecomposeScaledContractByPrescaling>(patterns.getContext(),
                                                    benefit);
}
