#pragma once
#include <vector>

class ThreadPool;
class ImagesLoader;

class Model {
public:
    using DecayCallback = float(*)(float, unsigned int, float, unsigned int);
    
    enum class Optimizer {
        GradientDescent, Momentum, Adam
    };
    
    enum class ActivationType {
        Sigmoid, ReLU
    };
    
    typedef struct LayerProperties {
        unsigned int numUnits;
        ActivationType activationType;
    } LayerProperties;
    
    typedef struct ModelParams {
        float learningRate = 0.0007f;
        unsigned int miniBatchSize = 64;
        float beta = 0.9f;
        float beta1 = 0.9f;
        float beta2 = 0.99f;
        float epsilon = 1e-8;
        unsigned int numEpochs = 5000;
        
        bool printCost = true;
        DecayCallback decay = nullptr;
        float decayRate = 1.0f;
        unsigned int timeInterval = 100;
        
        Optimizer optimizer = Optimizer::GradientDescent;
    } ModelParams;
    
    static constexpr unsigned int defaultSeed = 42;
    Model(unsigned int numInputFeatures, const std::vector<LayerProperties>& layerProperties);
    
    void Train(const ImagesLoader& imagesLoader,
               ThreadPool& threadPool,
               const ModelParams& modelParams,
               bool parallel = false,
               unsigned int seed = defaultSeed);
    
    typedef struct LayerInfo {
        // flattened weights matrix and biases vector
        std::vector<float> weights;
        std::vector<float> biases;
        std::vector<float> output;
        std::vector<float> activation;
        
        std::vector<float> dW;
        std::vector<float> dB;
        std::vector<float> dActivation;
        
        size_t numBatches;
        unsigned int numUnits;
        ActivationType activationType;
    } LayerInfo;
    
    const std::vector<LayerInfo>& GetLayers() const { return layers; }
private:
    unsigned int numInputFeatures;
    std::vector<LayerInfo> layers;
    
    typedef struct MiniBatch {
        std::vector<float> miniBatchX;
        std::vector<float> miniBatchY;
    } MiniBatch;
    
    void LayeredBackwardPropagation(const std::vector<float> &predictions,
                                    const std::vector<float> &labels,
                                    ThreadPool& threadPool,
                                    bool parallel);
    
    void LinearActivationBackward(LayerInfo& currentLayer,
                                  LayerInfo& nextLayer,
                                  ThreadPool& threadPool,
                                  bool parallel);
    
    void ComputeDZReLU(const std::vector<float>& dA,
                       std::vector<float>& dZ,
                       std::vector<float>& Z,
                       ThreadPool& threadPool,
                       bool parallel);
    
    void ComputeDZSigmoid(const std::vector<float>& dA,
                          const std::vector<float>& Z,
                          std::vector<float>& dZ,
                          ThreadPool& threadPool,
                          bool parallel);
    
    float ComputeCost(const std::vector<float> &predictions,
                      const std::vector<float> &labels,
                      size_t numBatches,
                      ThreadPool& threadPool,
                      bool parallel);
    
    void LayeredModelForward(const std::vector<float>& batchX,
                             const ModelParams& modelParams,
                             ThreadPool& threadPool,
                             bool parallel);
    void LinearActivationForward(unsigned int inputDim,
                                 unsigned int outputDim,
                                 const float* input,
                                 ActivationType activationType,
                                 LayerInfo& outputLayer,
                                 ThreadPool& threadPool,
                                 bool parallel);
    
    void LinearForward(unsigned int inputDim,
                       unsigned int outputDim,
                       const float* input,
                       LayerInfo& outputLayer,
                       ThreadPool& threadPool,
                       bool parallel);

    void CreateRandomMiniBatches(const ImagesLoader& imagesLoader,
                                 std::vector<MiniBatch>& miniBatches,
                                 ThreadPool& threadPool,
                                 unsigned int miniBatchSize,
                                 bool parallel,
                                 unsigned int seed = 0);
    
    void InitializeWeightsAndBiases(ThreadPool& threadPool, unsigned int seed, bool parallel,
                                    size_t miniBatchSize);
    
    float SafeClampValue(float input) const {
        if (input < 0.00001f) {
            return 0.00001f;
        }
        if (input > 0.9999f) {
            return 0.9999f;
        }
        return input;
    }
    
    friend class ModelTestsFixture;
};
