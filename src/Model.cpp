#include "Model.h"
#include <string>
#include <vector>
#include <algorithm>
#include <random>
#include <cmath>
#include <cassert>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include "ThreadPool.h"
#include "ImagesLoader.h"

Model::Model(unsigned int numInputFeatures, const std::vector<LayerProperties>& layerProperties) {
    if (layerProperties.empty()) {
        throw std::invalid_argument("Model needs at least one layer.");
    }
    this->numInputFeatures = numInputFeatures;
    
    size_t numLayers = layerProperties.size();
    this->layers.resize(numLayers);
    this->layers[0].numUnits = layerProperties[0].numUnits;
    this->layers[0].activationType = layerProperties[0].activationType;
    this->layers[0].weights.resize(layerProperties[0].numUnits * numInputFeatures);
    this->layers[0].biases.resize(layerProperties[0].numUnits);
    this->layers[0].dW.resize(layerProperties[0].numUnits * numInputFeatures);
    this->layers[0].dB.resize(layerProperties[0].numUnits);
    // L0 x num_features
    for (size_t i = 1; i < numLayers; i++) {
        // L(i) x L(i - 1). Multiplies by input layer and produces
        // output layer.
        this->layers[i].weights.resize(layerProperties[i].numUnits * layerProperties[i - 1].numUnits);
        this->layers[i].biases.resize(layerProperties[i].numUnits);
        this->layers[i].numUnits = layerProperties[i].numUnits;
        this->layers[i].activationType = layerProperties[i].activationType;
        this->layers[i].dW.resize(layerProperties[i].numUnits * numInputFeatures);
        this->layers[i].dB.resize(layerProperties[i].numUnits);
    }
}

void Model::Train(const ImagesLoader& imagesLoader,
                  ThreadPool& threadPool,
                  const ModelParams& modelParams,
                  bool parallel, unsigned int seed) {
    InitializeWeightsAndBiases(threadPool, seed, parallel, modelParams.miniBatchSize);
    
    ModelParams currentParams = modelParams;
    std::vector<float> costs;
    // adam update counter
    unsigned int t = 0;
    // number of training examples -- get from images loader
    unsigned long m = imagesLoader.GetNumImages();
    
    if (modelParams.optimizer == Optimizer::GradientDescent) {
        // TODO implement if required
    }
    else if (modelParams.optimizer == Optimizer::Momentum) {
        // TODO implement momentum
    }
    else if (modelParams.optimizer == Optimizer::Adam) {
        // TODO: implement adam
    }
    
    std::vector<float> yValues;
    
    unsigned int currentSeed = seed;
    std::vector<MiniBatch> miniBatches;
    for (unsigned int currEpoch = 0; currEpoch < modelParams.numEpochs; currEpoch++) {
        // Define the random minibatches. We increment the seed to distinctly reshuffle
        // the data set after each epoch.
        currentSeed++;
        
        CreateRandomMiniBatches(imagesLoader, miniBatches, threadPool, modelParams.miniBatchSize,
                                parallel, currentSeed);
        
        float costTotal = 0.0f;
        
        size_t numMiniBatches = miniBatches.size();
        for (size_t batchIndex = 0; batchIndex < numMiniBatches; batchIndex++) {
            const auto& miniBatchX = miniBatches[batchIndex].miniBatchX;
            const auto& miniBatchY = miniBatches[batchIndex].miniBatchY;
            
            LayeredModelForward(miniBatchX, modelParams, threadPool, parallel);
            
            size_t numLayers = this->layers.size();
            costTotal += ComputeCost(this->layers[numLayers - 1].activation, miniBatchY,
                                     // pass number of batches here -- can be undersized for last batch
                                     // since batch size might not fit evently into samples
                                     miniBatchX.size() / numInputFeatures,
                                     threadPool, parallel);
            
            // TODO backwards prop, also make sure to prevent log of zero values here
            
            // TODO update params
        }
        
        // average over costs
        float costAverage = costTotal / numMiniBatches;
        
        if (modelParams.decay != nullptr) {
            // TODO
        }

        // TODO print
    }
    
    // TODO: set params and final cost
}

void Model::LayeredBackwardPropagation(const std::vector<float> &predictions,
                                       const std::vector<float> &labels,
                                       ThreadPool& threadPool,
                                       bool parallel) {
    size_t numLayers = layers.size();
    
    // TODO: validate all code here before running
    // IMPORTANT: Use labels size here for size -- we might have a bunch of mini batches
    // where the last batch is smaller than expected. predictions would be sized assuming
    // all items are sized to each mini batch size!
    size_t numSamples = labels.size();
    std::vector<float> derivLastLayer(numSamples);
    //  derivLayerL = - (np.divide(labels, predictions) - np.divide(1 - labels, 1 - predictions))
    if (parallel) {
        // TODO
    }
    else {
        for (unsigned int i = 0; i < numSamples; i++) {
            float clampedPrediction = SafeClampValue(predictions[i]);
            derivLastLayer[i] = - labels[i]/clampedPrediction + (1.0f - labels[i])/(1.0f - clampedPrediction);
        }
    }
    
    // compute derivatives to layer before last
    memcpy(this->layers[numLayers - 1].dActivation.data(), derivLastLayer.data(),
           derivLastLayer.size() * sizeof(float));
    // use dA of last layer to compute
    // dA of previous layer
    // dW of last layer
    // db of last layer
    LinearActivationBackward(this->layers[numLayers - 1], this->layers[numLayers],
                             threadPool, parallel);
    
    for (size_t layerIndex = numLayers - 2; layerIndex >= 0; layerIndex--) {
        // use derivative dA from next layer to compute:
        // dA of current layer
        // dW of next layer
        // db of next layer
        LinearActivationBackward(this->layers[layerIndex], this->layers[layerIndex + 1],
                                 threadPool, parallel);
    }
}

void Model::LinearActivationBackward(LayerInfo& currentLayer,
                                     LayerInfo& nextLayer,
                                     ThreadPool& threadPool,
                                     bool parallel) {
    // NOTE: activation is based on next layer
    if (currentLayer.activationType == Model::ActivationType::Sigmoid) {
        // TODO call sigmoid here
    }
    else {
        // TODO call relu deriv here
    }
}

void Model::ComputeDZReLU(const std::vector<float>& dA,
                          std::vector<float>& dZ,
                          std::vector<float>& Z,
                          ThreadPool& threadPool,
                          bool parallel) {
    // TODO: parallelize
    for(size_t i = 0; i < dZ.size(); i++) {
        dZ[i] = dA[i];
        // set to zero if z is <= 0
        if (Z[i] <= 0.0f) {
            dZ[i] = 0.0f;
        }
    }
}

void Model::ComputeDZSigmoid(const std::vector<float>& dA,
                             const std::vector<float>& Z,
                             std::vector<float>& dZ,
                             ThreadPool& threadPool,
                             bool parallel) {
    // TODO: parallelize
    for(size_t i = 0; i < Z.size(); i++) {
        float sVal = 1.0f / (1.0f + exp(-Z[i]));
        dZ[i] = dA[i] * sVal * (1.0f - sVal);
    }
}

float Model::ComputeCost(const std::vector<float> &predictions,
                         const std::vector<float> &labels,
                         size_t numBatches,
                         ThreadPool& threadPool,
                         bool parallel) {
    // IMPORTANT: Use labels size here for size -- we might have a bunch of mini batches
    // where the last batch is smaller than expected. predictions would be sized assuming
    // all items are sized to each mini batch size!
    size_t numSamples = labels.size();

    // In Python, the function would be:
    // cost = (1./m) *(-np.dot(labels, np.log(predictions).T) - np.dot(1-labels, np.log(1-predictions).T))
    // So we convert that to C++ here.
    float cost = 0.0f;
    float labelsDotLogPred = 0.0f;
    float oneMinusDotProduct = 0.0f;
    if (parallel) {
        std::vector<float> normalDotVec(numSamples), oneMinusDotVec(numSamples);
        auto batchWorker = [&normalDotVec, &oneMinusDotVec, &labels, &predictions, this]
            (size_t sampleBegin, size_t sampleEnd) {
            for (size_t i = sampleBegin; i < sampleEnd; i++) {
                // An example 0 or 1 would cause issues when log(val) or log(1.0 - val) is computed
                // so clamp!
                float predictionSafeClamp = std::clamp(predictions[i], 0.001f, 0.999f);
                normalDotVec[i] = labels[i] * log(predictionSafeClamp);
                oneMinusDotVec[i] = (1.0f - labels[i]) * log(1.0f - predictionSafeClamp);
            }
        };
        threadPool.ParallelFor(numSamples, batchWorker);
        for (size_t i = 0; i < numSamples; i++) {
            labelsDotLogPred += normalDotVec[i];
            oneMinusDotProduct += oneMinusDotVec[i];
        }
    }
    else {
        for (size_t i = 0; i < numSamples; i++) {
            float predictionSafeClamp = SafeClampValue(predictions[i]);
            labelsDotLogPred += labels[i] * log(predictionSafeClamp);
            oneMinusDotProduct += (1.0f - labels[i]) * log(1.0f - predictionSafeClamp);
        }
    }
    
    float sum = -labelsDotLogPred - oneMinusDotProduct;
    cost = (1.0f/numSamples) * sum;
    return cost;
}

void Model::LayeredModelForward(const std::vector<float>& batchX,
                                const ModelParams& modelParams,
                                ThreadPool& threadPool,
                                bool parallel) {
    size_t numLayers = layers.size();
    
    // each batch (X) is num_parameters x num_samples_per_batch
    // per layer:
    // a) the weight dimension would be num_output_dim x num_input_dim
    // b) b is num_input_dim
    // output dimension for activation would be num_output_dim x num_samples (num batches here)
    for (size_t layerIndex = 0; layerIndex < numLayers; layerIndex++) {
        // need to specify the num batches per layer -- each batch is the
        // number_of_batches x num_input_features_per_image, so the number of batches
        // so dividing by input features recovers the number of batches
        this->layers[layerIndex].numBatches = batchX.size() / numInputFeatures;
        LinearActivationForward(layerIndex == 0 ? this->numInputFeatures :
                                this->layers[layerIndex-1].numUnits,
                                this->layers[layerIndex].numUnits,
                                layerIndex == 0 ? batchX.data() : layers[layerIndex - 1].activation.data(),
                                this->layers[layerIndex].activationType,
                                this->layers[layerIndex],
                                threadPool,
                                parallel);
    }
}

void Model::LinearActivationForward(unsigned int inputDim,
                                    unsigned int outputDim,
                                    const float* input,
                                    ActivationType activationType,
                                    LayerInfo& outputLayer,
                                    ThreadPool& threadPool,
                                    bool parallel) {
    LinearForward(inputDim, outputDim, input, outputLayer,
                  threadPool, parallel);
    
    // output dims would be output_dims x num_batch_samples
    std::function<float(float)> activation;
    if (activationType == ActivationType::Sigmoid) {
        activation = [](float input) {
            return 1.0f / (1.0f + std::exp(-input));
        };
    } else {
        activation = [](float input) {
            return std::max(0.0f, input);
        };
    }
    
    size_t numValuesOut = outputDim * outputLayer.numBatches;
    if (parallel) {
        auto batchWorker = [&activation, &outputLayer]
                            (size_t batchBeginIndex, size_t batchEndIndex) {
            for (size_t i = batchBeginIndex; i < batchEndIndex; i++) {
                outputLayer.activation[i] = activation(outputLayer.output[i]);
            }
        };
        threadPool.ParallelFor(numValuesOut, batchWorker);
    }
    else {
        for (unsigned int i = 0; i < numValuesOut; i++) {
            // TODO: careful with values exactly zero -- when input into binary cross-entropy
            // equation, you will get log of zero! Same goes for exactly 1.0!
            outputLayer.activation[i] = activation(outputLayer.output[i]);
        }
    }
}

void Model::LinearForward(unsigned int inputDim,
                          unsigned int outputDim,
                          const float* input,
                          LayerInfo& outputLayer,
                          ThreadPool& threadPool,
                          bool parallel) {
    // Computes W*X + b
    // input is input_dims x num_batch_samples
    // weights are ouput_dims x input_dims, biases are output_dims x 1
    // output dims would be output_dims x num_batch_samples
    
    size_t numBatches = outputLayer.numBatches;
    // assume row order
    if (parallel) {
        // note that split across batches, but this might not be the best way
        auto batchWorker = [outputDim, inputDim, numBatches, input,
                            &outputLayer](size_t sampleBatchBegin, size_t sampleBatchEnd) {
            // rows for output
            for (unsigned int outIndex = 0; outIndex < outputDim; outIndex++) {
                // columns for output
                for (size_t batchIndex = sampleBatchBegin; batchIndex < sampleBatchEnd; batchIndex++) {
                    float total = 0.0f;
                    // when computing output, go along input dimension
                    for (unsigned int inIndex = 0; inIndex < inputDim; inIndex++) {
                        total +=
                            // weights: go across a row of weights, as a function of input index
                            // the row is picked by out index
                            outputLayer.weights[outIndex * inputDim + inIndex] *
                            // go down a column of input, by skipping rows, each of size batch
                            // go down as a function of input index
                            input[inIndex * numBatches + batchIndex];
                    }
                    total += outputLayer.biases[outIndex];
                    // set final output
                    outputLayer.output[outIndex * numBatches + batchIndex] = total;
                }
            }
        };
        threadPool.ParallelFor(numBatches, batchWorker);
    }
    else {
        // rows for output
        for (unsigned int outIndex = 0; outIndex < outputDim; outIndex++) {
            // columns for output
            for (unsigned int batchIndex = 0; batchIndex < numBatches; batchIndex++) {
                float total = 0.0f;
                // when computing output, go along input dimension
                for (unsigned int inIndex = 0; inIndex < inputDim; inIndex++) {
                    total +=
                        // weights: go across a row of weights, as a function of input index
                        // the row is picked by out index
                        outputLayer.weights[outIndex * inputDim + inIndex] *
                        // go down a column of input, by skipping rows, each of size batch
                        // go down as a function of input index
                        input[inIndex * numBatches + batchIndex];
                }
                total += outputLayer.biases[outIndex];
                // set final output
                outputLayer.output[outIndex * numBatches + batchIndex] = total;
            }
        }
    }
}

void Model::CreateRandomMiniBatches(const ImagesLoader& imagesLoader,
                                    std::vector<MiniBatch>& miniBatches,
                                    ThreadPool& threadPool,
                                    unsigned int miniBatchSize,
                                    bool parallel,
                                    unsigned int seed) {
    miniBatches.clear();
    
    // split images into batches
    size_t numImages = imagesLoader.GetNumImages();
    std::vector<size_t> samplesPerm(numImages);
    // for from 0 to samples.end()-1
    std::iota(samplesPerm.begin(), samplesPerm.end(), 0u);
    // shuffle them using a seed
    std::mt19937 randGen(seed);
    std::shuffle(samplesPerm.begin(), samplesPerm.end(), randGen);
    
    // create re-usable chunks to store features, and also output chunks.
    unsigned int numFeaturesPerImage = imagesLoader.GetNumberOfFeaturesPerImage();
    // a portion of the data will be complete, while remaining will need to set up manually
    size_t numCompleteMiniBatches = floor(numImages / miniBatchSize);
    const auto& originalYValues = imagesLoader.GetYValues();
    const auto& originalXValues = imagesLoader.GetData();
    
    miniBatches.resize(numCompleteMiniBatches);
    if (parallel) {
        auto batchWorker = [&originalXValues, &originalYValues, &miniBatches,
                            &samplesPerm, numFeaturesPerImage, miniBatchSize]
                            (size_t batchBeginIndex, size_t batchEndIndex) {
            size_t featuresPerBatch = numFeaturesPerImage * miniBatchSize;
            std::vector<float> featureBatch(featuresPerBatch);
            std::vector<float> outputBatch(miniBatchSize);
            
            size_t featSampleSizeBytes = numFeaturesPerImage * sizeof(float);
            // we split up the data into batches, so go through each one
            for (size_t batchIndex = batchBeginIndex; batchIndex < batchEndIndex; batchIndex++) {
                size_t batchSampleBeginIndex = batchIndex * miniBatchSize;
                size_t batchSampleEndIndex = batchSampleBeginIndex + miniBatchSize;
                
                // for each batch, go through each sample (i.e. image) -- each batch contains multiple images
                for (size_t batchSampleI = batchSampleBeginIndex; batchSampleI < batchSampleEndIndex;
                     batchSampleI++) {
                    // key: apply perm!
                    size_t permIndex = samplesPerm[batchSampleI];
                    size_t sourceFeatureOffset = permIndex * numFeaturesPerImage;
                    
                    // each sample needs to know how far it is in a batch
                    size_t featureBatchOffset = (batchSampleI - batchSampleBeginIndex) * numFeaturesPerImage;
                    size_t outputBatchOffset = (batchSampleI - batchSampleBeginIndex);
                    memcpy(featureBatch.data() + featureBatchOffset,
                           originalXValues.data() + sourceFeatureOffset,
                           featSampleSizeBytes);
                    memcpy(outputBatch.data() + outputBatchOffset,
                           originalYValues.data() + permIndex,
                           sizeof(float));
                }
                
                miniBatches[batchIndex] = MiniBatch{featureBatch, outputBatch};
            }
        };
        threadPool.ParallelFor(numCompleteMiniBatches, batchWorker);
    }
    else {
        size_t featuresPerBatch = numFeaturesPerImage * miniBatchSize;
        std::vector<float> featureBatch(featuresPerBatch);
        std::vector<float> outputBatch(miniBatchSize);
        
        size_t imageSizeBytes = numFeaturesPerImage * sizeof(float);
        // we split up the data into batches, so go through each one
        for (size_t batchIndex = 0; batchIndex < numCompleteMiniBatches; batchIndex++) {
            size_t batchSampleBeginIndex = batchIndex * miniBatchSize;
            size_t batchSampleEndIndex = batchSampleBeginIndex + miniBatchSize;
            
            // for each batch, go through each sample (i.e. image) -- each batch contains multiple images
            for (size_t batchSampleI = batchSampleBeginIndex; batchSampleI < batchSampleEndIndex;
                 batchSampleI++) {
                // key: apply perm!
                size_t permIndex = samplesPerm[batchSampleI];
                size_t sourceFeatureOffset = permIndex * numFeaturesPerImage;
                
                // each sample needs to know how far it is in a batch
                size_t featureBatchOffset = (batchSampleI - batchSampleBeginIndex) * numFeaturesPerImage;
                size_t outputBatchOffset = (batchSampleI - batchSampleBeginIndex);
                memcpy(featureBatch.data() + featureBatchOffset,
                       originalXValues.data() + sourceFeatureOffset,
                       imageSizeBytes);
                memcpy(outputBatch.data() + outputBatchOffset,
                       originalYValues.data() + permIndex,
                       sizeof(float));
            }
            
            miniBatches[batchIndex] = MiniBatch{featureBatch, outputBatch};
        }
    }
    
    // handling case where last minibatch is incomplete
    if (numImages % miniBatchSize != 0) {
        size_t lastFeatureOffset = numCompleteMiniBatches * numFeaturesPerImage * miniBatchSize;
        size_t lastOutputOffset = numCompleteMiniBatches * miniBatchSize;
        size_t numRemainingSamples = numImages - lastOutputOffset;
        std::vector<float> lastFeatChunk(numFeaturesPerImage * numRemainingSamples);
        std::vector<float> lastOutputChunk(numRemainingSamples);
        memcpy(lastFeatChunk.data(), originalXValues.data() + lastFeatureOffset,
               numFeaturesPerImage * numRemainingSamples * sizeof(float));
        memcpy(lastOutputChunk.data(), originalYValues.data() + lastOutputOffset,
               numRemainingSamples * sizeof(float));
        miniBatches.emplace_back(MiniBatch{lastFeatChunk, lastOutputChunk});
    }
}

void Model::InitializeWeightsAndBiases(ThreadPool& threadPool, unsigned int seed, bool parallel,
                                       size_t miniBatchSize) {
    size_t numLayers = layers.size();
    
    for (size_t i = 0; i < numLayers; i++) {
        this->layers[i].output.resize(miniBatchSize * this->layers[i].numUnits);
        this->layers[i].activation.resize(miniBatchSize * this->layers[i].numUnits);
        this->layers[i].dActivation.resize(miniBatchSize * this->layers[i].numUnits);
    }

    for (size_t i = 0; i < numLayers; i++) {
        // He initialization: normal noise scaled by sqrt(2 / fanIn), which keeps
        // the activation variance roughly steady as it passes through the layers.
        size_t fanIn = (i == 0) ? numInputFeatures : layers[i - 1].numUnits;
        float standardDeviation = std::sqrt(2.0f / static_cast<float>(fanIn));
        
        std::vector<float>& weights = layers[i].weights;
        // Weights are drawn in fixed-size chunks, each from its own generator seeded by
        // (seed, layer, chunk). Results depend only on the seed and chunk size, never on
        // how many threads ran, so a run reproduces on any machine and the serial and
        // parallel paths produce identical weights.
        // Chunk size trades off two costs. Each chunk seeds its own mt19937, which
        // costs tens of microseconds, so chunks must be big enough that drawing the
        // numbers dominates the seeding. But they must be small enough that a large
        // layer yields more chunks than threads, or some workers sit idle.
        // Any multiple of 16 floats (one 64-byte cache line) keeps chunk seams off
        // shared cache lines; this size is far above that for the reasons above.
        constexpr size_t chunkSize = 65536;
        // let's say you have 100000 weights. chunk size is 65536.
        // that's about 1.5 chunks. You need to take the remainder into account.
        // So we add chunkSize-1 to round up. This is similar to
        //  ceil(a / b) written as (a + b - 1) / b. Why -1? Well if you had
        // 131,072 weights, which is exactly 2x the chunk size, adding chunkSize would
        // cause the num chunks to be 3 after the division. if we add chunkSize-1,
        // we would still be at 2.
        size_t numChunks = (weights.size() + chunkSize - 1) / chunkSize;
        
        // Fills chunks [chunkBegin, chunkEnd). Used by both paths below.
        auto fillChunks = [&](size_t chunkBegin, size_t chunkEnd) {
            for (size_t c = chunkBegin; c < chunkEnd; c++) {
                std::seed_seq seq{seed, static_cast<unsigned int>(i), static_cast<unsigned int>(c)};
                std::mt19937 generator(seq);
                std::normal_distribution<float> distribution(0.0f, standardDeviation);
                size_t begin = c * chunkSize;
                size_t end = std::min(begin + chunkSize, weights.size());
                for (size_t w = begin; w < end; w++) { weights[w] = distribution(generator); }
            }
        };
        
        if (parallel) {
            threadPool.ParallelFor(numChunks, fillChunks);
        }
        else {
            fillChunks(0, numChunks);
        }
        // biases start at zero. Unlike zero weights, this causes no symmetry
        // problem -- the random weights already break it.
        std::fill(layers[i].biases.begin(), layers[i].biases.end(), 0.0f);
    }
}
