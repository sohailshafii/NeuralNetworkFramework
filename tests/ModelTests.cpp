#include <gtest/gtest.h>

#include <vector>
#include <filesystem>
#include <memory>
#include <array>
#include <tuple>

#include "Model.h"
#include "ThreadPool.h"
#include "ImagesLoader.h"
// implementation lives in ImagesLoader.cpp, so only the declarations here.
#include "stb_image_write.h"

class ModelTestsFixture : public ::testing::Test {
protected:
    std::shared_ptr<ImagesLoader> trainingImages;
    std::shared_ptr<Model> modelInstance;

    void SetUp() override {
        std::filesystem::path folder = std::filesystem::temp_directory_path() /
                 ("nnf_loader_test_" + std::to_string(::getpid()));
        std::filesystem::create_directories(folder);

        struct Spec { const char* name; int width; int height; };
        const std::string positiveLabel = "cat";
        const Spec specs[] = {
            {"cat_0.png", 10, 8},
            {"dog_1.png", 64, 64},
            {"cat_2.png", 100, 70},
            {"bird_3.png", 3, 5},
            {"cat_4.png", 128, 96},
            {"dog_5.png", 33, 17},
        };
        int seed = 0;
        for (const Spec& spec : specs) {
            std::vector<unsigned char> pixels(spec.width * spec.height * EXPECTED_CHANNELS);
            for (size_t i = 0; i < pixels.size(); i++) {
                // deterministic but non-uniform content
                pixels[i] = static_cast<unsigned char>((i * 7 + seed * 13) % 256);
            }
            seed++;
            std::string path = (folder / spec.name).string();
            int ok = stbi_write_png(path.c_str(), spec.width, spec.height, EXPECTED_CHANNELS,
                                    pixels.data(), spec.width * EXPECTED_CHANNELS);
            ASSERT_NE(ok, 0) << "failed to write " << path;
        }
        
        ThreadPool pool(4);
        trainingImages = std::make_shared<ImagesLoader>(positiveLabel, folder.string(), pool, true);
        std::filesystem::remove_all(folder);
        
        // layer 0 is large enough to span several chunks; the rest are small.
        const unsigned int numInputFeatures = trainingImages->GetNumberOfFeaturesPerImage();
        const std::vector<Model::LayerProperties> layerInfos = {
            {20, Model::ActivationType::Sigmoid},
            {7, Model::ActivationType::Sigmoid},
            {5, Model::ActivationType::Sigmoid},
            {1, Model::ActivationType::ReLU}
        };
        modelInstance = std::make_shared<Model>(numInputFeatures, layerInfos);
    }
    
    void CreateRandomMiniBatches(Model& model,
                                 std::vector<std::vector<float>>& batchesX,
                                 std::vector<std::vector<float>>& batchesY,
                                 ThreadPool& threadPool,
                                 unsigned int miniBatchSize,
                                 bool parallel,
                                 unsigned int seed) {
        std::vector<Model::MiniBatch> miniBatches;
        model.CreateRandomMiniBatches(*trainingImages, miniBatches, threadPool, 64, false);
        batchesX.resize(miniBatches.size());
        batchesY.resize(miniBatches.size());
        for(size_t i = 0; i < miniBatches.size(); i++) {
            batchesX[i].resize(miniBatches[i].miniBatchX.size() * sizeof(float));
            batchesY[i].resize(miniBatches[i].miniBatchY.size() * sizeof(float));
            memcpy(batchesX[i].data(), miniBatches[i].miniBatchX.data(),
                   miniBatches[i].miniBatchX.size() * sizeof(float));
            memcpy(batchesY[i].data(), miniBatches[i].miniBatchY.data(),
                   miniBatches[i].miniBatchY.size() * sizeof(float));
        }
        
    }
    
    void InitializeInputs(std::vector<float>& input,
                          Model::LayerInfo& layerInfo,
                          unsigned int& numInputSamples,
                          unsigned int& numInputsToLayer,
                          unsigned int& numOutputLayer,
                          std::vector<float>& answerLinear) {
        // For this test, need to set weights, biases, and output sizes
        // along with input array.
        // Weights array would be num_outputs x num_inputs = 2 x 3
        // Input array would be num_inputs x num_samples = 3 x 4
        numInputsToLayer = 3;
        numInputSamples = 4;
        numOutputLayer = 2;
        layerInfo = Model::LayerInfo {
            .weights = std::vector<float>(numOutputLayer * numInputsToLayer),
            .biases = std::vector<float>(numOutputLayer),
            .output = std::vector<float>(numOutputLayer * numInputSamples),
            .activation = std::vector<float>(numOutputLayer * numInputSamples),
            .numBatches = numInputSamples,
            .numUnits = numOutputLayer,
            .activationType = Model::ActivationType::ReLU
        };
        // Make sure linear forward works -- it's just multiplying by weights and adding bias values.
        // the input and answer is prepared for testing
        input.resize(numInputSamples * numInputsToLayer);
        input[0] = 1.0f; input[1] = 2.0f; input[2] = 1.0f; input[3] = 2.0f;
        input[4] = 3.0f; input[5] = 2.0f; input[6] = 4.0f; input[7] = 1.0f;
        input[8] = 1.0f; input[9] = 3.0f; input[10] = 1.0f; input[11] = 3.0f;

        layerInfo.weights[0] = 1.0f; layerInfo.weights[1] = 2.0f; layerInfo.weights[2] = 3.0f;
        layerInfo.weights[3] = 1.0f; layerInfo.weights[4] = 2.0f; layerInfo.weights[5] = 4.0f;
        
        layerInfo.biases[0] = -17.0f; layerInfo.biases[1] = 3.0f;
        
        // product for linear forward is:
        // 10 15 12 13
        // 11 18 13 16
        // added with biases:
        // -7 -2 -5 -4
        // 14 21 16 19
        answerLinear = {
          -7.0f, -2.0f, -5.0f, -4.0f,
          14.0f, 21.0f, 16.0f, 19.0f
        };
    }
    
    void DoLinearForward(unsigned int inputDim, unsigned int numOutputLayer,
                         float* data, Model::LayerInfo& layerInfo, ThreadPool& threadPool, bool parallel) {
        modelInstance->LinearForward(inputDim,
                                     numOutputLayer,
                                     data,
                                     layerInfo,
                                     threadPool,
                                     parallel);
    }
    
    void DoLinearActivationForward(unsigned int inputDim, unsigned int numOutputLayer,
                                   float* data, Model::LayerInfo& layerInfo, ThreadPool& threadPool, bool parallel,
                                   Model::ActivationType activationType) {
        modelInstance->LinearActivationForward(inputDim, numOutputLayer,
                                               data, activationType, layerInfo,
                                               threadPool, parallel);
    }
    
    float ComputeCost(const std::vector<float>& predictions,
                      const std::vector<float>& labels,
                      size_t numBatches,
                      ThreadPool& threadPool,
                      bool parallel) {
        return modelInstance->ComputeCost(labels, predictions, numBatches, threadPool, parallel);
    }

    void TearDown() override {
    }
};

TEST_F(ModelTestsFixture, ParallelBatchesMatchesSerial) {
    ThreadPool pool(4);
    
    Model::ModelParams modelParams {
       .learningRate = 0.0007f,
       .miniBatchSize = 64,
       .beta = 0.9f,
       .beta1 = 0.9f,
       .beta2 = 0.99f,
       .epsilon = 1e-8,
       .numEpochs = 30,
           
       .printCost = true,
       .decay = nullptr,
       .decayRate = 1.0f,
       .timeInterval = 100,
           
       .optimizer = Model::Optimizer::GradientDescent
    };
    std::vector<std::vector<float>> miniBatchesSamplesSerial, miniBatchesOutSerial;
    std::vector<std::vector<float>> miniBatchesSamplesParallel, minBatchesOutParallel;
    CreateRandomMiniBatches(*modelInstance, miniBatchesSamplesSerial,
                            miniBatchesOutSerial, pool, 64, false, 42);
    CreateRandomMiniBatches(*modelInstance, miniBatchesSamplesParallel,
                            minBatchesOutParallel, pool, 64, true, 42);
    
    size_t numTotalBatchesSerial = miniBatchesSamplesSerial.size();
    size_t numTotalBatchesParallel = miniBatchesSamplesParallel.size();
    
    ASSERT_EQ(numTotalBatchesSerial, numTotalBatchesParallel);
    
    for (size_t i = 0; i < numTotalBatchesSerial; i++) {
        auto sizeFeatSerial = miniBatchesSamplesSerial[i].size();
        auto sizeOutSerial = miniBatchesOutSerial[i].size();
        auto sizeFeatParallel = miniBatchesSamplesParallel[i].size();
        auto sizeOutParallel = minBatchesOutParallel[i].size();
        
        ASSERT_EQ(sizeFeatSerial, sizeFeatParallel);
        ASSERT_EQ(sizeOutSerial, sizeOutParallel);
        
        EXPECT_EQ(miniBatchesSamplesSerial[i], miniBatchesSamplesParallel[i]);
        EXPECT_EQ(miniBatchesOutSerial[i], minBatchesOutParallel[i]);
    }
}

TEST_F(ModelTestsFixture, LinearForwardWorks) {
    std::vector<float> input;
    Model::LayerInfo layerInfo;
    unsigned int numInputSamples;
    unsigned int numInputsToLayer;
    unsigned int numOutputLayer;
    std::vector<float> answer;

    ThreadPool pool(4);
    InitializeInputs(input, layerInfo, numInputSamples,
                     numInputsToLayer, numOutputLayer, answer);
    DoLinearForward(numInputsToLayer, numOutputLayer, input.data(), layerInfo, pool, false);

    ASSERT_EQ(answer.size(), layerInfo.output.size());
    for (unsigned int i = 0; i < answer.size(); i++) {
        EXPECT_FLOAT_EQ(answer[i], layerInfo.output[i]) << "Linear forward (serial) mismatch at index " << i;
    }
    
    InitializeInputs(input, layerInfo, numInputSamples,
                     numInputsToLayer, numOutputLayer, answer);
    DoLinearForward(numInputsToLayer, numOutputLayer, input.data(), layerInfo, pool, true);
    ASSERT_EQ(answer.size(), layerInfo.output.size());
    for (unsigned int i = 0; i < answer.size(); i++) {
        EXPECT_FLOAT_EQ(answer[i], layerInfo.output[i]) << "Linear forward (parallel) mismatch at index " << i;
    }
}

TEST_F(ModelTestsFixture, LinearActivationWorks) {
    std::vector<float> input;
    Model::LayerInfo layerInfo;
    unsigned int numInputSamples;
    unsigned int numInputsToLayer;
    unsigned int numOutputLayer;
    std::vector<float> answer;
    ThreadPool pool(4);

    std::function<float(float)> activation;
    std::array<std::tuple<Model::ActivationType, std::function<float(float)>>, 2> activations {
        {
            {
                Model::ActivationType::Sigmoid,
                [] (float input) {
                    return 1.0f / (1.0f + std::exp(-input));
                }
            },
            {
                Model::ActivationType::ReLU,
                [] (float input) {
                    return std::max(0.0f, input);
                }
            }
        }
    };
    
    for (const auto& activationTuple : activations) {
        InitializeInputs(input, layerInfo, numInputSamples,
                         numInputsToLayer, numOutputLayer, answer);
        DoLinearActivationForward(numInputsToLayer, numOutputLayer,
                                  input.data(), layerInfo, pool, false,
                                  std::get<0>(activationTuple));
        ASSERT_EQ(answer.size(), layerInfo.output.size());
        const std::function<float(float)>& activation = std::get<1>(activationTuple);
        for (unsigned int i = 0; i < answer.size(); i++) {
            answer[i] = activation(answer[i]);
            EXPECT_FLOAT_EQ(answer[i], layerInfo.activation[i]) << "Linear activation forward (serial) mismatch at index " << i;
        }
        
        
        InitializeInputs(input, layerInfo, numInputSamples,
                         numInputsToLayer, numOutputLayer, answer);
        DoLinearActivationForward(numInputsToLayer, numOutputLayer,
                                  input.data(), layerInfo, pool, true,
                                  std::get<0>(activationTuple));
        ASSERT_EQ(answer.size(), layerInfo.output.size());
        for (unsigned int i = 0; i < answer.size(); i++) {
            answer[i] = activation(answer[i]);
            EXPECT_FLOAT_EQ(answer[i], layerInfo.activation[i]) << "Linear activation forward (parallel) mismatch at index " << i;
        }
    }
}

TEST_F(ModelTestsFixture, CostFunctionWorks) {
    ThreadPool pool(4);
    std::vector<float> labels = {0.0f, 1.0f};
    std::vector<float> predictions = {0.99f, 0.99f};
    float computedCost = ComputeCost(labels, predictions, 2, pool, false);
    EXPECT_NEAR(computedCost, 2.3076103f, 1e-2);
}

TEST_F(ModelTestsFixture, CostFunctionParallelWorks) {
    ThreadPool pool(4);
    std::vector<float> labels = {0.0f, 1.0f};
    std::vector<float> predictions = {0.99f, 0.99f};
    float computedCostSerial = ComputeCost(labels, predictions, 2, pool, false);
    float computedCostParallel = ComputeCost(labels, predictions, 2, pool, true);
    EXPECT_NEAR(computedCostSerial, computedCostParallel, 1e-2);
}
