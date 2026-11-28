#include <gtest/gtest.h>

#include <vector>
#include <filesystem>
#include <memory>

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
    
    void DoLinearForward(unsigned int numInputSamples, unsigned int numOutputLayer,
                         float* data, Model::LayerInfo& layerInfo, bool parallel) {
        modelInstance->LinearForward(numInputSamples,
                                     numOutputLayer,
                                     data,
                                     layerInfo,
                                     false);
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
    auto trainStart = std::chrono::steady_clock::now();
    /*model.Train(trainingData, pool,
                modelParams,
                trainingArgs.runParallel);*/
   /* const ImagesLoader& imagesLoader,
                      ThreadPool& threadPool,
                      const ModelParams& modelParams,
                      bool parallel, unsigned int seed*/
    
    /*CreateRandomMiniBatches(const ImagesLoader& imagesLoader,
     std::vector<MiniBatch>& miniBatches,
     ThreadPool& threadPool,
     unsigned int miniBatchSize,
     bool parallel,
     unsigned int seed)*/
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
    // For this test, need to set weights, biases, and output sizes
    // along with input array.
    // Weights array would be num_outputs x num_inputs = 2 x 3
    // Input array would be num_inputs x num_samples = 3 x 3
    unsigned int numInputsToLayer = 3;
    unsigned int numInputSamples = 3;
    unsigned int numOutputLayer = 2;
    Model::LayerInfo layerInfo {
        .weights = std::vector<float>(numOutputLayer * numInputsToLayer),
        .biases = std::vector<float>(numOutputLayer),
        .output = std::vector<float>(numOutputLayer * numInputSamples),
        .activation = std::vector<float>(numOutputLayer * numInputSamples),
        .numBatches = numInputSamples,
        .numUnits = numOutputLayer,
        .activationType = Model::ActivationType::ReLU
    };
    // Make sure linear forward works -- it's just multiplying by weights and adding bias values.
    std::vector<float> input = std::vector<float>(numInputSamples * numInputsToLayer);
    input[0] = 1.0f; input[1] = 2.0f; input[2] = 1.0f;
    input[3] = 3.0f; input[4] = 2.0f; input[5] = 4.0f;
    input[6] = 1.0f; input[7] = 3.0f; input[8] = 1.0f;

    layerInfo.weights[0] = 1.0f; layerInfo.weights[1] = 2.0f; layerInfo.weights[2] = 3.0f;
    layerInfo.weights[3] = 1.0f; layerInfo.weights[4] = 2.0f; layerInfo.weights[5] = 4.0f;
    
    layerInfo.biases[0] = 2.0f; layerInfo.biases[1] = 3.0f;

    DoLinearForward(numInputSamples, numOutputLayer, input.data(),
                    layerInfo, false);
    
    // product is:
    // 10 15 12
    // 11 18 13
    // added with biases:
    // 12 17 14
    // 14 21 16
    
    std::vector<float> answer = {
      12.0f, 17.0f, 14.0f,
      14.0f, 21.0f, 16.0f
    };
    
    for (unsigned int i = 0; i < 6; i++) {
        EXPECT_FLOAT_EQ(answer[i], layerInfo.output[i]) << "Linear forward (serial) mismatch at index " << i;
    }
}
