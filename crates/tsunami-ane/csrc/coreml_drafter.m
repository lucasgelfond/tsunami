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
        MLMultiArray *tokArr = [[MLMultiArray alloc]
            initWithShape:@[@1, @(num_tokens)]
                 dataType:MLMultiArrayDataTypeInt32
                    error:&error];
        if (!tokArr) {
            write_err(err_buf, err_cap, error.localizedDescription);
            return -1;
        }
        int32_t *tokPtr = (int32_t *)tokArr.dataPointer;
        for (size_t i = 0; i < num_tokens; i++) {
            tokPtr[i] = (int32_t)context_tokens[i];
        }

        NSMutableDictionary<NSString *, id> *dict = [NSMutableDictionary dictionary];
        NSString *tokKey = [NSString stringWithUTF8String:handle->input_tokens_name];
        dict[tokKey] = [MLFeatureValue featureValueWithMultiArray:tokArr];

        if (target_features && feature_len > 0) {
            MLMultiArray *featArr = [[MLMultiArray alloc]
                initWithShape:@[@1, @(feature_len)]
                     dataType:MLMultiArrayDataTypeFloat32
                        error:&error];
            if (!featArr) {
                write_err(err_buf, err_cap, error.localizedDescription);
                return -1;
            }
            memcpy(featArr.dataPointer, target_features, feature_len * sizeof(float));
            NSString *featKey = [NSString stringWithUTF8String:handle->input_features_name];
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
        MLMultiArray *outArr = outVal.multiArrayValue;
        if (!outArr) {
            write_err(err_buf, err_cap, @"Core ML output missing multiArrayValue");
            return -1;
        }

        size_t count = (size_t)outArr.count;
        if (count > max_draft_k) count = max_draft_k;

        if (outArr.dataType == MLMultiArrayDataTypeInt32) {
            const int32_t *p = (const int32_t *)outArr.dataPointer;
            for (size_t i = 0; i < count; i++) out_draft_tokens[i] = (uint32_t)p[i];
        } else {
            for (size_t i = 0; i < count; i++) {
                out_draft_tokens[i] = (uint32_t)[[outArr objectAtIndexedSubscript:i] intValue];
            }
        }
        return (int32_t)count;
    }
}
