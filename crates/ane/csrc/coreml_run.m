// Runs a Core ML model whose inputs and outputs are all half-precision arrays of fixed shape, on the caller's own memory.

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <stdint.h>
#include <string.h>

static void fail(char *err, size_t cap, NSString *message) {
    strlcpy(err, message.UTF8String ?: "unknown Core ML error", cap);
}

void *tsunami_model_load(const char *path, char *err, size_t cap) {
    @autoreleasepool {
        MLModelConfiguration *config = [MLModelConfiguration new];
        config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        NSError *error = nil;
        MLModel *model = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:@(path)] configuration:config error:&error];
        if (!model) {
            fail(err, cap, error.localizedDescription);
            return NULL;
        }
        return (void *)CFBridgingRetain(model);
    }
}

void tsunami_model_free(void *model) {
    CFRelease(model);
}

/// The shape of an input or output, into `shape`; its rank, or 0 where there is no such half-precision array.
size_t tsunami_model_shape(void *handle, const char *name, size_t *shape, size_t most) {
    @autoreleasepool {
        MLModelDescription *about = ((__bridge MLModel *)handle).modelDescription;
        MLFeatureDescription *feature = about.inputDescriptionsByName[@(name)] ?: about.outputDescriptionsByName[@(name)];
        MLMultiArrayConstraint *array = feature.multiArrayConstraint;
        if (!array || array.dataType != MLMultiArrayDataTypeFloat16 || array.shape.count > most) return 0;
        for (size_t i = 0; i < array.shape.count; i++) shape[i] = array.shape[i].unsignedLongValue;
        return array.shape.count;
    }
}

static MLMultiArray *wrap(MLFeatureDescription *feature, void *data, NSError **error) {
    NSArray<NSNumber *> *shape = feature.multiArrayConstraint.shape;
    NSMutableArray<NSNumber *> *strides = [NSMutableArray array];
    NSInteger stride = 1;
    for (NSNumber *size in shape.reverseObjectEnumerator) {
        [strides insertObject:@(stride) atIndex:0];
        stride *= size.integerValue;
    }
    return [[MLMultiArray alloc] initWithDataPointer:data shape:shape dataType:MLMultiArrayDataTypeFloat16 strides:strides deallocator:nil error:error];
}

int32_t tsunami_model_run(void *handle, const char *const *in_names, void *const *in, size_t ins, const char *const *out_names, void *const *out, size_t outs,
                          char *err, size_t cap) {
    @autoreleasepool {
        MLModel *model = (__bridge MLModel *)handle;
        MLModelDescription *about = model.modelDescription;
        NSError *error = nil;
        NSMutableDictionary *given = [NSMutableDictionary dictionary], *backings = [NSMutableDictionary dictionary];
        for (size_t i = 0; i < ins + outs; i++) {
            BOOL input = i < ins;
            NSString *name = @(input ? in_names[i] : out_names[i - ins]);
            MLFeatureDescription *feature = input ? about.inputDescriptionsByName[name] : about.outputDescriptionsByName[name];
            MLMultiArray *array = feature ? wrap(feature, input ? in[i] : out[i - ins], &error) : nil;
            if (!array) {
                fail(err, cap, error.localizedDescription ?: [@"the model has no " stringByAppendingString:name]);
                return -1;
            }
            (input ? given : backings)[name] = array;
        }
        MLPredictionOptions *options = [MLPredictionOptions new];
        options.outputBackings = backings;
        MLDictionaryFeatureProvider *features = [[MLDictionaryFeatureProvider alloc] initWithDictionary:given error:&error];
        id<MLFeatureProvider> result = features ? [model predictionFromFeatures:features options:options error:&error] : nil;
        if (!result) {
            fail(err, cap, error.localizedDescription);
            return -1;
        }
        // Core ML may answer in memory of its own instead.
        for (NSString *name in backings) {
            MLMultiArray *answer = [result featureValueForName:name].multiArrayValue;
            if (answer != backings[name] && ![answer isEqual:backings[name]]) {
                fail(err, cap, [name stringByAppendingString:@" was not written in place"]);
                return -1;
            }
        }
        return 0;
    }
}
