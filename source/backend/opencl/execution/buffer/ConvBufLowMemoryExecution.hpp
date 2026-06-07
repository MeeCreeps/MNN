//
//  ConvBufLowMemoryExecution.hpp
//  MNN
//
//  Created by MNN on 2023/10/12.
//  Copyright © 2018, Alibaba Group Holding Limited
//

#ifdef MNN_LOW_MEMORY
#ifndef MNN_OPENCL_BUFFER_CLOSED
#ifndef ConvBufLowMemoryExecution_hpp
#define ConvBufLowMemoryExecution_hpp
#include "core/ConvolutionCommon.hpp"
#include "ConvBufExecution.hpp"

namespace MNN {
namespace OpenCL {

class ConvBufLowMemoryExecution : public ConvBufCommonExecution, public CommonExecution {
public:
    ConvBufLowMemoryExecution(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs, const MNN::Op *op, Backend *backend);
    ConvBufLowMemoryExecution(std::shared_ptr<ConvBufResource> resource, const MNN::Op* op, Backend* backend);
    virtual ~ConvBufLowMemoryExecution();
    virtual ErrorCode onResize(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) override;
    virtual ErrorCode onExecute(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) override;
    virtual bool onClone(Backend* bn, const Op* op, Execution** dst) override;
private:
    int getExecuteTime();
    void getInfoFromOpLowMemory(void *weight_ptr);
    void set1x1WeightLowMemory();
    void setGeneralWeightLowMemory();
    void tuneGeneralCaseLowMemory(Tensor * input, Tensor * output);
	void useFPWeightGemmLowMemory(Tensor * input, Tensor * output);
    void tuneGemvLowMemory(Tensor * input, Tensor * output);
    void tuneGemmLowMemory(Tensor * input, Tensor * output);
    bool convertToQuantWeight1x1Buffer(cl::Buffer input);
    std::vector<int> mPaddings{0, 0};
    std::vector<uint32_t> mGlobalWorkSize{1, 1, 1};
    std::vector<uint32_t> mLocalWorkSize{1, 1, 1, 1};
    void *mFilterDataPtr = nullptr;
    bool mUseFPWeight = false;
    std::shared_ptr<Tensor> mConvGemmInpTensor;
    std::shared_ptr<Tensor> mConvGemmOutTensor;
    std::shared_ptr<Tensor> mConvGemmWeightTensor;
    std::shared_ptr<KernelWrap> mBufferToConv1x1Kernel = nullptr;
    uint32_t batchConvMode = 0; // batch > 1 convolution input arrage mode. 0 is need tune; 1 arrage to n/4chw4; 2 arrage to c/4hwn4
    std::shared_ptr<StrassenMatrixComputor> mStrassenComputor;
    cl_mem mInputImage1d = nullptr;
    cl_mem mGemmInputImage1d = nullptr;

#ifdef MNN_USE_ELASTIC
    // Spec §5 Hook B requires that, after a reload, the kernel sees the
    // FRESH cl::Buffer (the old one was freed/pooled). MNN normally captures
    // the buffer reference inside the cl::Kernel object once via setArg at
    // onResize-time, then dispatches many times — works because nothing
    // changes the buffer. With elastic, eviction frees the cl::Buffer; the
    // kernel's captured cl_mem becomes dangling. Fix: record every
    // (kernel*, arg_index) pair we bound mKernelBuffer to in onResize, then
    // re-setArg per onExecute after ensure_and_touch potentially swaps in
    // a fresh buffer. mDequantScaleOffsetBuffer is not elastic-managed in
    // phase 1 (small, always-resident) so we don't track it here.
    // Hold shared_ptr (not raw) because KernelWrap's destructor recycles
    // the cl::Kernel into a pool, leaving the raw KernelWrap address
    // dangling. The shared_ptr keeps KernelWrap alive until we explicitly
    // clear bindings at the next onResize.
    struct ElasticKBufBinding { std::shared_ptr<KernelWrap> kw; int arg_index; };
    std::vector<ElasticKBufBinding> mElasticKBufBindings;
#endif
};

} // namespace OpenCL
} // namespace MNN
#endif /* ConvBufLowMemoryExecution_hpp */
#endif /* MNN_OPENCL_BUFFER_CLOSED */
#endif /* MNN_LOW_MEMORY */