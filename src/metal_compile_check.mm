#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <stdio.h>
#include <fstream>
#include <sstream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <file1.metal> [file2.metal ...]\n", argv[0]);
        return 2;
    }
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "ERROR: No Metal device found\n");
            return 1;
        }
        size_t max_tg = (size_t)[dev maxThreadgroupMemoryLength];
        int failed = 0;

        for (int i = 1; i < argc; i++) {
            const char* path = argv[i];
            std::ifstream ifs(path);
            if (!ifs) {
                fprintf(stderr, "[FAIL] cannot open %s\n", path);
                failed = 1;
                continue;
            }
            std::ostringstream oss;
            oss << ifs.rdbuf();
            std::string src = oss.str();

            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.languageVersion = MTLLanguageVersion3_2;
            if ([opts respondsToSelector:@selector(setMathMode:)]) {
                opts.mathMode = MTLMathModeSafe;
            }
            NSError* err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()]
                                                   options:opts
                                                     error:&err];
            if (!lib) {
                fprintf(stderr, "[FAIL] compile %s:\n%s\n", path,
                        err ? [[err localizedDescription] UTF8String] : "(unknown error)");
                failed = 1;
                continue;
            }
            if (err) {
                // Compiler warnings
                fprintf(stderr, "[WARN] %s:\n%s\n", path, [[err localizedDescription] UTF8String]);
            }

            NSArray<NSString*>* fns = [lib functionNames];
            int kcount = 0;
            for (NSString* name in fns) {
                id<MTLFunction> fn = [lib newFunctionWithName:name];
                if (fn.functionType != MTLFunctionTypeKernel) continue;
                kcount++;
                NSError* perr = nil;
                id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&perr];
                if (!pso) {
                    fprintf(stderr, "[FAIL] PSO %s::%s:\n%s\n", path, [name UTF8String],
                            perr ? [[perr localizedDescription] UTF8String] : "(unknown error)");
                    failed = 1;
                    continue;
                }
                size_t tg_mem = (size_t)[pso staticThreadgroupMemoryLength];
                if (tg_mem > max_tg) {
                    fprintf(stderr, "[FAIL] %s::%s staticThreadgroupMemoryLength=%zu > max=%zu\n",
                            path, [name UTF8String], tg_mem, max_tg);
                    failed = 1;
                }
                printf("  [PSO OK] %s::%-38s maxThreads=%4lu staticTG=%5zu\n",
                       path, [name UTF8String],
                       (unsigned long)[pso maxTotalThreadsPerThreadgroup], tg_mem);
            }
            printf("[OK] %s (%d kernels)\n", path, kcount);
        }
        return failed;
    }
}
