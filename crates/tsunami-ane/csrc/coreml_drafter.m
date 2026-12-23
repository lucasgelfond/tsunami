// Public Core ML Apple Neural Engine (ANE) speculative drafter bridge.
// Uses `MLComputeUnitsCPUAndNeuralEngine` (100% App Store & TestFlight safe on iOS & macOS).

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

typedef struct TsunamiCoreMlHandle {
    __strong MLModel *model;
    char input_tokens_name[64];
    char input_features_name[64];
    char output_tokens_name[64];
} TsunamiCoreMlHandle;

static void write_err(char *err_buf, size_t err_cap, NSString *msg) {
    if (!err_buf || err_cap == 0) return;
    const char *utf8 = msg ? [msg UTF8String] : "unknown Core ML error";
    if (!utf8) utf8 = "unknown Core ML error";
    strncpy(err_buf, utf8, err_cap - 1);
    err_buf[err_cap - 1] = '\0';
}

int32_t tsunami_coreml_compile(
    const char *mlmodel_path,
    const char *out_mlmodelc_path,
    char *err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!mlmodel_path || !out_mlmodelc_path) {
            write_err(err_buf, err_cap, @"null path passed to tsunami_coreml_compile");
            return -1;
        }
        NSURL *srcUrl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:mlmodel_path]];
        NSURL *dstUrl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:out_mlmodelc_path]];
        NSError *error = nil;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        NSURL *compiledUrl = [MLModel compileModelAtURL:srcUrl error:&error];
#pragma clang diagnostic pop
        if (!compiledUrl) {
            write_err(err_buf, err_cap, error ? error.localizedDescription : @"MLModel compileModelAtURL failed");
            return -1;
        }
        NSFileManager *fm = [NSFileManager defaultManager];
        [fm removeItemAtURL:dstUrl error:nil];
        if (![fm copyItemAtURL:compiledUrl toURL:dstUrl error:&error]) {
            write_err(err_buf, err_cap, error ? error.localizedDescription : @"failed to copy compiled mlmodelc");
            [fm removeItemAtURL:compiledUrl error:nil];
            return -1;
        }
        [fm removeItemAtURL:compiledUrl error:nil];
        return 0;
    }
}

TsunamiCoreMlHandle *tsunami_coreml_load(
    const char *mlmodelc_path,
    const char *input_tokens_name,
    const char *input_features_name,
    const char *output_tokens_name,
    char *err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!mlmodelc_path) {
            write_err(err_buf, err_cap, @"null mlmodelc path");
            return NULL;
        }
        NSString *pathStr = [NSString stringWithUTF8String:mlmodelc_path];
        NSURL *url = [NSURL fileURLWithPath:pathStr];

        MLModelConfiguration *config = [[MLModelConfiguration alloc] init];
        config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;

        NSError *error = nil;
        MLModel *model = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
        if (!model) {
            write_err(err_buf, err_cap, error ? error.localizedDescription : @"MLModel load failed");
            return NULL;
        }

        TsunamiCoreMlHandle *handle = (TsunamiCoreMlHandle *)calloc(1, sizeof(TsunamiCoreMlHandle));
        if (!handle) {
            write_err(err_buf, err_cap, @"out of memory");
            return NULL;
        }
        handle->model = model;
        strncpy(handle->input_tokens_name, input_tokens_name ? input_tokens_name : "input_ids", 63);
        strncpy(handle->input_features_name, input_features_name ? input_features_name : "target_features", 63);
        strncpy(handle->output_tokens_name, output_tokens_name ? output_tokens_name : "draft_tokens", 63);
        return handle;
    }
}

void tsunami_coreml_free(TsunamiCoreMlHandle *handle) {
    @autoreleasepool {
        if (!handle) return;
        handle->model = nil;
        free(handle);
    }
}

int32_t tsunami_coreml_expects_features(TsunamiCoreMlHandle *handle) {
    @autoreleasepool {
        if (!handle || !handle->model) return 0;
        NSString *featKey = [NSString stringWithUTF8String:handle->input_features_name];
        return handle->model.modelDescription.inputDescriptionsByName[featKey] != nil ? 1 : 0;
    }
}

int32_t tsunami_coreml_draft(
    TsunamiCoreMlHandle *handle,
    const uint32_t *context_tokens,
    size_t num_tokens,
    const float *target_features,
    size_t feature_len,
    uint32_t *out_draft_tokens,
    size_t max_draft_k,
    char *err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (!handle || !handle->model || !context_tokens || !out_draft_tokens || num_tokens == 0 || max_draft_k == 0) {
            write_err(err_buf, err_cap, @"invalid arguments to tsunami_coreml_draft");
            return -1;
        }

        NSError *error = nil;
        NSString *tokKey = [NSString stringWithUTF8String:handle->input_tokens_name];
        MLModelDescription *desc = handle->model.modelDescription;
        MLFeatureDescription *tokDesc = desc.inputDescriptionsByName[tokKey];
        MLMultiArrayConstraint *tokConstraint = tokDesc.multiArrayConstraint;

        // Adapt input shape for fixed-length or ranged Core ML ANE models (right-aligned tail).
        NSArray<NSNumber *> *shape = @[@1, @(num_tokens)];
        size_t targetLen = num_tokens;
        MLMultiArrayDataType dataType = MLMultiArrayDataTypeInt32;

        if (tokConstraint) {
            if (tokConstraint.dataType == MLMultiArrayDataTypeInt32 ||
                tokConstraint.dataType == MLMultiArrayDataTypeFloat32 ||
                tokConstraint.dataType == MLMultiArrayDataTypeFloat16) {
                dataType = tokConstraint.dataType;
            }
            NSArray<NSNumber *> *defaultShape = tokConstraint.shape;
            MLMultiArrayShapeConstraint *sc = tokConstraint.shapeConstraint;
            if (sc.type == MLMultiArrayShapeConstraintTypeRange && sc.sizeRangeForDimension.count > 0) {
                NSRange lastRange = sc.sizeRangeForDimension.lastObject.rangeValue;
                size_t lo = (size_t)lastRange.location;
                size_t hi = (lastRange.length == NSUIntegerMax) ? num_tokens : (size_t)(lastRange.location + lastRange.length - 1);
                if (targetLen < lo) targetLen = lo;
                if (hi > 0 && targetLen > hi) targetLen = hi;
                shape = (sc.sizeRangeForDimension.count == 1) ? @[@(targetLen)] : @[@1, @(targetLen)];
            } else if (defaultShape.count > 0) {
                NSInteger fixedLast = defaultShape.lastObject.integerValue;
                if (fixedLast > 0) {
                    targetLen = (size_t)fixedLast;
                    shape = (defaultShape.count == 1) ? @[@(targetLen)] : @[@1, @(targetLen)];
                }
            }
        }

        MLMultiArray *tokArr = [[MLMultiArray alloc]
            initWithShape:shape
                 dataType:dataType
                    error:&error];
        if (!tokArr) {
            write_err(err_buf, err_cap, error.localizedDescription);
            return -1;
        }

        size_t copyCount = (num_tokens < targetLen) ? num_tokens : targetLen;
        size_t srcOffset = num_tokens - copyCount;
        size_t dstOffset = targetLen - copyCount;

        if (dataType == MLMultiArrayDataTypeInt32) {
            int32_t *tokPtr = (int32_t *)tokArr.dataPointer;
            if (dstOffset > 0) memset(tokPtr, 0, dstOffset * sizeof(int32_t));
            for (size_t i = 0; i < copyCount; i++) {
                tokPtr[dstOffset + i] = (int32_t)context_tokens[srcOffset + i];
            }
        } else if (dataType == MLMultiArrayDataTypeFloat32) {
            float *tokPtr = (float *)tokArr.dataPointer;
            if (dstOffset > 0) memset(tokPtr, 0, dstOffset * sizeof(float));
            for (size_t i = 0; i < copyCount; i++) {
                tokPtr[dstOffset + i] = (float)context_tokens[srcOffset + i];
            }
        } else {
            for (size_t i = 0; i < dstOffset; i++) {
                tokArr[i] = @0;
            }
            for (size_t i = 0; i < copyCount; i++) {
                tokArr[dstOffset + i] = @(context_tokens[srcOffset + i]);
            }
        }

        NSMutableDictionary<NSString *, id> *dict = [NSMutableDictionary dictionary];
        dict[tokKey] = [MLFeatureValue featureValueWithMultiArray:tokArr];

        NSString *featKey = [NSString stringWithUTF8String:handle->input_features_name];
        MLFeatureDescription *featDesc = desc.inputDescriptionsByName[featKey];
        if (featDesc != nil) {
            MLMultiArrayConstraint *fc = featDesc.multiArrayConstraint;
            MLMultiArrayDataType fType = MLMultiArrayDataTypeFloat32;
            size_t fLen = (feature_len > 0) ? feature_len : 1;
            NSArray<NSNumber *> *fShape = @[@1, @(fLen)];
            if (fc) {
                if (fc.dataType == MLMultiArrayDataTypeFloat16 || fc.dataType == MLMultiArrayDataTypeFloat32) {
                    fType = fc.dataType;
                }
                if (fc.shape.count > 0 && fc.shape.lastObject.integerValue > 0) {
                    fLen = (size_t)fc.shape.lastObject.integerValue;
                    fShape = (fc.shape.count == 1) ? @[@(fLen)] : @[@1, @(fLen)];
                }
            }
            MLMultiArray *featArr = [[MLMultiArray alloc] initWithShape:fShape dataType:fType error:&error];
            if (!featArr) {
                write_err(err_buf, err_cap, error.localizedDescription);
                return -1;
            }
            size_t copyF = (target_features && feature_len > 0) ? ((feature_len < fLen) ? feature_len : fLen) : 0;
            if (fType == MLMultiArrayDataTypeFloat32) {
                float *fp = (float *)featArr.dataPointer;
                if (copyF > 0) memcpy(fp, target_features, copyF * sizeof(float));
                if (copyF < fLen) memset(fp + copyF, 0, (fLen - copyF) * sizeof(float));
            } else {
                for (size_t i = 0; i < copyF; i++) featArr[i] = @(target_features[i]);
                for (size_t i = copyF; i < fLen; i++) featArr[i] = @0;
            }
            dict[featKey] = [MLFeatureValue featureValueWithMultiArray:featArr];
        }

        MLDictionaryFeatureProvider *provider =
            [[MLDictionaryFeatureProvider alloc] initWithDictionary:dict error:&error];
        if (!provider) {
            write_err(err_buf, err_cap, error.localizedDescription);
            return -1;
        }

        id<MLFeatureProvider> result = [handle->model predictionFromFeatures:provider error:&error];
        if (!result) {
            write_err(err_buf, err_cap, error.localizedDescription);
            return -1;
        }

        NSString *outKey = [NSString stringWithUTF8String:handle->output_tokens_name];
        MLFeatureValue *outVal = [result featureValueForName:outKey];
        if (!outVal) {
            for (NSString *name in result.featureNames) {
                MLFeatureValue *cand = [result featureValueForName:name];
                if (cand.multiArrayValue != nil) {
                    outVal = cand;
                    break;
                }
            }
        }
        MLMultiArray *outArr = outVal.multiArrayValue;
        if (!outArr) {
            write_err(err_buf, err_cap, @"Core ML output missing multiArrayValue");
            return -1;
        }

        size_t totalCount = (size_t)outArr.count;
        size_t written = 0;

        if (outArr.dataType == MLMultiArrayDataTypeInt32) {
            size_t count = (totalCount > max_draft_k) ? max_draft_k : totalCount;
            const int32_t *p = (const int32_t *)outArr.dataPointer;
            for (size_t i = 0; i < count; i++) {
                if (p[i] < 0) break;
                out_draft_tokens[written++] = (uint32_t)p[i];
            }
        } else if (totalCount >= max_draft_k * 2) {
            // Floating-point parallel block logits [K, V] -> inline per-slot argmax
            size_t stride = totalCount / max_draft_k;
            for (size_t slot = 0; slot < max_draft_k; slot++) {
                size_t base = slot * stride;
                size_t bestIdx = 0;
                double bestVal = -1e30;
                for (size_t j = 0; j < stride; j++) {
                    double v = [[outArr objectAtIndexedSubscript:(base + j)] doubleValue];
                    if (v > bestVal) {
                        bestVal = v;
                        bestIdx = j;
                    }
                }
                out_draft_tokens[written++] = (uint32_t)bestIdx;
            }
        } else {
            size_t count = (totalCount > max_draft_k) ? max_draft_k : totalCount;
            for (size_t i = 0; i < count; i++) {
                int32_t v = [[outArr objectAtIndexedSubscript:i] intValue];
                if (v < 0) break;
                out_draft_tokens[written++] = (uint32_t)v;
            }
        }
        return (int32_t)written;
    }
}
