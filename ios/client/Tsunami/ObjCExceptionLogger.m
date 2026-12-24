#import <Foundation/Foundation.h>
#import <objc/objc-exception.h>
#include <stdio.h>

static objc_exception_preprocessor prev_preprocessor = NULL;

static id tsunami_exception_preprocessor(id exception) {
    if ([exception isKindOfClass:[NSException class]]) {
        NSException *ex = (NSException *)exception;
        NSString *msg = [NSString stringWithFormat:
            @"[tsunami-objc-exception] %@: %@\n%@\n",
            ex.name ?: @"(nil)",
            ex.reason ?: @"(nil)",
            ex.callStackSymbols ?: @[]
        ];
        fprintf(stderr, "%s", msg.UTF8String);
        fflush(stderr);
        NSArray<NSString *> *docs = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES);
        if (docs.count > 0) {
            NSString *path = [docs[0] stringByAppendingPathComponent:@"last_objc_exception.txt"];
            [msg writeToFile:path atomically:YES encoding:NSUTF8StringEncoding error:nil];
        }
    }
    return prev_preprocessor ? prev_preprocessor(exception) : exception;
}

void tsunami_install_objc_exception_logger(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        prev_preprocessor = objc_setExceptionPreprocessor(tsunami_exception_preprocessor);
    });
}
