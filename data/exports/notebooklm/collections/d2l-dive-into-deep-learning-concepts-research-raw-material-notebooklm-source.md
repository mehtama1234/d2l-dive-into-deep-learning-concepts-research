# d2l-dive-into-deep-learning-concepts-research — Collection: raw-material

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-07`) | Files: 21

## Source: `raw-material/extracted/part1-basics-pytorch.txt`

# Dive into Deep Learning — Part 1: Basics (PyTorch)
# Source URL: https://d2l.ai/pdf/parts/Dive-into-Deep-Learning-basics-pytorch.pdf
# PDF SHA-256: 76ce1186073dcad57e3b50f5fee198c96c7e24acb83e100b01246d5a08abbf42
# Pages: 612

=== PAGE 1/612 ===
Dive into
Deep Learning
B A S I C S
Alexander J Smola
Aston Zhang · Zachary C Lipton · Mu Li · Alexander J Smola 1st edition)

=== PAGE 2/612 ===
Dive into Deep Learning,version2026.11.26.

=== PAGE 3/612 ===
Tableofcontents
Basics 1
1 Preliminaries 3
1.1 DataManipulation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 3
1.1.1 TensorCreation . . . . . . . . . . . . . . . . . . . . . . . . . . . 4
1.1.2 ReshapingandIndexing . . . . . . . . . . . . . . . . . . . . . . . 6
1.1.3 Operations . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 11
1.1.4 MemoryandConversion . . . . . . . . . . . . . . . . . . . . . . 14
1.1.5 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 16
1.1.6 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 16
1.2 DataPreprocessing . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 17
1.2.1 LoadingandInspecting . . . . . . . . . . . . . . . . . . . . . . . 18
1.2.2 CleaningandEncoding . . . . . . . . . . . . . . . . . . . . . . . 20
1.2.3 ScalingandConverting . . . . . . . . . . . . . . . . . . . . . . . 23
1.2.4 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 25
1.2.5 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 25
1.3 LinearAlgebra . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 27
1.3.1 Scalars,Vectors,Matrices,andTensors . . . . . . . . . . . . . . . 28
1.3.2 ElementwiseOperationsandReductions . . . . . . . . . . . . . . 30
1.3.3 Products . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 31
1.3.4 Norms . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 34
1.3.5 EigenvectorsandEigenvalues . . . . . . . . . . . . . . . . . . . . 37
1.3.6 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 39
1.3.7 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 39
1.4 Calculus . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 41
1.4.1 Derivatives . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 42
1.4.2 PartialDerivativesandGradients . . . . . . . . . . . . . . . . . . 45
1.4.3 TheChainRule . . . . . . . . . . . . . . . . . . . . . . . . . . . 49
1.4.4 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 50
1.4.5 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 50
1.5 AutomaticDifferentiation . . . . . . . . . . . . . . . . . . . . . . . . . . 52
1.5.1 ComputingGradients . . . . . . . . . . . . . . . . . . . . . . . . 52
1.5.2 ControllingtheGraph . . . . . . . . . . . . . . . . . . . . . . . . 55
1.5.3 DifferentiatingPrograms . . . . . . . . . . . . . . . . . . . . . . 56
1.5.4 ForwardandReverseMode . . . . . . . . . . . . . . . . . . . . . 57
1.5.5 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 58
1.5.6 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 58
iii

=== PAGE 4/612 ===
iv TABLE OF CONTENTS
1.6 ProbabilityandStatistics . . . . . . . . . . . . . . . . . . . . . . . . . . 59
1.6.1 Sampling . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 60
1.6.2 EventsandRandomVariables . . . . . . . . . . . . . . . . . . . . 61
1.6.3 ExpectationandVariance . . . . . . . . . . . . . . . . . . . . . . 64
1.6.4 EstimationError . . . . . . . . . . . . . . . . . . . . . . . . . . 65
1.6.5 ConditionalProbability . . . . . . . . . . . . . . . . . . . . . . . 67
1.6.6 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 69
1.6.7 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 70
2 LinearRegression 73
2.1 LinearRegression . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 73
2.1.1 TheModelandtheLoss . . . . . . . . . . . . . . . . . . . . . . . 74
2.1.2 MinimizingtheLoss . . . . . . . . . . . . . . . . . . . . . . . . . 77
2.1.3 SquaredLossandGaussianNoise . . . . . . . . . . . . . . . . . . 82
2.1.4 LinearRegressionasaNeuralNetwork . . . . . . . . . . . . . . . 85
2.1.5 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 85
2.1.6 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 86
2.2 SyntheticData . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 88
2.2.1 GeneratingtheData . . . . . . . . . . . .

## Source: `raw-material/extracted/part2-language-models-pytorch.txt`

# Dive into Deep Learning — Part 2: Language Models (PyTorch)
# Source URL: https://d2l.ai/pdf/parts/Dive-into-Deep-Learning-language-models-pytorch.pdf
# PDF SHA-256: b5f88eb55122313195566523e9d0496389cdee179d36c9c939c3a5ebbc810d4c
# Pages: 878

=== PAGE 1/878 ===
Dive into
Deep Learning
L A N G U A G E  M O D E L S
Alexander J Smola

=== PAGE 2/878 ===
Dive into Deep Learning,version2026.11.26.

=== PAGE 3/878 ===
Tableofcontents
LanguageModels 1
18 WorkingwithPretrainedLanguageModels 3
ResourcesandFurtherReading . . . . . . . . . . . . . . . . . . . . . . . . . 4
18.1 PretrainedModelswithHuggingFace . . . . . . . . . . . . . . . . . . . 5
18.1.1 AFirstLoad . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 6
18.1.2 CheckpointsontheHub . . . . . . . . . . . . . . . . . . . . . . . 8
18.1.3 TokenizersandGeneration . . . . . . . . . . . . . . . . . . . . . 16
18.1.4 ReadingaConfiguration . . . . . . . . . . . . . . . . . . . . . . . 20
18.1.5 MemoryandSpeed . . . . . . . . . . . . . . . . . . . . . . . . . 28
18.1.6 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 46
18.1.7 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 47
18.2 AReleasedCheckpointintheBook’sOwnCode . . . . . . . . . . . . . . . 49
18.2.1 TheQwen3BlockasaDiff . . . . . . . . . . . . . . . . . . . . . . 50
18.2.2 TheWeightMap . . . . . . . . . . . . . . . . . . . . . . . . . . . 59
18.2.3 End‑to‑EndAgreement . . . . . . . . . . . . . . . . . . . . . . . 64
18.2.4 LocalizingaFailingPort . . . . . . . . . . . . . . . . . . . . . . . 79
18.2.5 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 88
18.2.6 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 89
18.3 PromptingandIn‑ContextLearning . . . . . . . . . . . . . . . . . . . . 91
18.3.1 PromptsasTokenSequences . . . . . . . . . . . . . . . . . . . . 94
18.3.2 Few‑ShotPrompting . . . . . . . . . . . . . . . . . . . . . . . . . 102
18.3.3 SensitivitytotheDemonstrations . . . . . . . . . . . . . . . . . . 120
18.3.4 In‑ContextLearningandWeightUpdates . . . . . . . . . . . . . . 128
18.3.5 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 133
18.3.6 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 134
18.4 ScoringLanguageModels . . . . . . . . . . . . . . . . . . . . . . . . . . 136
18.4.1 DatasetsandCheckpoints . . . . . . . . . . . . . . . . . . . . . . 137
18.4.2 LikelihoodScores . . . . . . . . . . . . . . . . . . . . . . . . . . 140
18.4.3 LikelihoodofRunningText . . . . . . . . . . . . . . . . . . . . . 150
18.4.4 GeneratedAnswers . . . . . . . . . . . . . . . . . . . . . . . . . 157
18.4.5 RankingsunderDifferentConventions . . . . . . . . . . . . . . . 172
18.4.6 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 187
18.4.7 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 187
18.5 EvaluationSuites,JudgesandErrorBars . . . . . . . . . . . . . . . . . . 189
18.5.1 ErrorBarsforModelComparisons . . . . . . . . . . . . . . . . . 193
18.5.2 Benchmarks,SuitesandContamination . . . . . . . . . . . . . . . 203
iii

=== PAGE 4/878 ===
iv TABLE OF CONTENTS
18.5.3 ModelJudges . . . . . . . . . . . . . . . . . . . . . . . . . . . . 220
18.5.4 ReproducibleReports . . . . . . . . . . . . . . . . . . . . . . . . 237
18.5.5 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 240
18.5.6 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 240
18.6 Interpretability . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 243
18.6.1 ReadingtheResidualStream . . . . . . . . . . . . . . . . . . . . 247
18.6.2 ActivationPatching . . . . . . . . . . . . . . . . . . . . . . . . . 262
18.6.3 SparseAutoencoders . . . . . . . . . . . . . . . . . . . . . . . . 272
18.6.4 Steering . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 287
18.6.5 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 297
18.6.6 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 297
18.7 ModelsbehindanAPI . . . . . . . . . . . . . . . . . . . . . . . . . . . . 300
18.7.1 TheChat‑CompletionsProtocol . . . . . . . . . . . . . . . . . . . 301
18.7.2 AMeasuringClient . . . . . . . . . . . . . . . . . . . . . . . . . 311
18.7.3 ConcurrencyandThroughput . . . . . . . . . . . . . . . . . . . . 318
18.7.4 Accuracy,CostandReproducibility . . . . . . . . . . . . . . . . . 325
18.7.5 LimitsofaHostedModel . . . . . . . . . 

## Source: `raw-material/extracted/part3-advanced-pytorch.txt`

# Dive into Deep Learning — Part 3: Advanced Topics (PyTorch)
# Source URL: https://d2l.ai/pdf/parts/Dive-into-Deep-Learning-advanced-pytorch.pdf
# PDF SHA-256: 82227f179a9cc54fc2eed6df212e6c1ecc1d4a6c0f240fc09f68219f1f281973
# Pages: 1146

=== PAGE 1/1146 ===
Dive into
Deep Learning
A D V A N C E D
Alexander J Smola · Rasool Fakoor

=== PAGE 2/1146 ===
Dive into Deep Learning,version2026.11.26.

=== PAGE 3/1146 ===
Tableofcontents
Advanced 1
9 OptimizationAlgorithms 5
9.1 LandscapesandGradientDescent . . . . . . . . . . . . . . . . . . . . . 6
9.1.1 OptimizationLandscapesandtheConditionNumber . . . . . . . . 7
9.1.2 CriticalPoints,SaddlePoints,andPlateaus . . . . . . . . . . . . . 10
9.1.3 TheDescentGuaranteeandStabilityofMinima . . . . . . . . . . . 12
9.1.4 TheEdgeofStability . . . . . . . . . . . . . . . . . . . . . . . . . 14
9.1.5 Newton’sMethodandPreconditioning . . . . . . . . . . . . . . . 17
9.1.6 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 18
9.1.7 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 19
9.2 StochasticandMinibatchGradientDescent . . . . . . . . . . . . . . . . 20
9.2.1 StochasticGradientDescent . . . . . . . . . . . . . . . . . . . . . 20
9.2.2 Minibatches . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 23
9.2.3 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 28
9.2.4 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 28
9.3 TwoTestModels . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 29
9.3.1 TheLanguageModelTinyLM . . . . . . . . . . . . . . . . . . . . 29
9.3.2 TheImageClassifierFashionCNN . . . . . . . . . . . . . . . . . . 32
9.3.3 TrainingHarnessandEvaluationHelpers . . . . . . . . . . . . . . 33
9.3.4 BaselineMinibatchSGDRunsandExperimentalProtocol . . . . . 36
9.3.5 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 38
9.3.6 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 38
9.4 Momentum . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 39
9.4.1 TheMomentumMethod . . . . . . . . . . . . . . . . . . . . . . . 39
9.4.2 AccelerationandCriticalDamping . . . . . . . . . . . . . . . . . 42
9.4.3 MomentumonData . . . . . . . . . . . . . . . . . . . . . . . . . 44
9.4.4 NesterovMomentum . . . . . . . . . . . . . . . . . . . . . . . . 46
9.4.5 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 47
9.4.6 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 48
9.5 AdamandAdamW . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 48
9.5.1 Per‑CoordinateAdaptiveLearningRates . . . . . . . . . . . . . . 49
9.5.2 AdamonaLanguageModel . . . . . . . . . . . . . . . . . . . . . 53
9.5.3 DecoupledWeightDecay(AdamW) . . . . . . . . . . . . . . . . . 57
9.5.4 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 61
9.5.5 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 61
9.6 Muon . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 62
iii

=== PAGE 4/1146 ===
iv TABLE OF CONTENTS
9.6.1 NormsandSteepestDescent . . . . . . . . . . . . . . . . . . . . 63
9.6.2 OrthogonalizationbyNewton–Schulz . . . . . . . . . . . . . . . . 65
9.6.3 MuonfromScratch . . . . . . . . . . . . . . . . . . . . . . . . . 67
9.6.4 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 72
9.6.5 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 72
9.7 Schedules . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 72
9.7.1 Learning‑RateDecayontheNoisyValley . . . . . . . . . . . . . . 73
9.7.2 DecayShapesonaLanguageModel . . . . . . . . . . . . . . . . . 75
9.7.3 Learning‑RateWarmup . . . . . . . . . . . . . . . . . . . . . . . 77
9.7.4 Warmup–Stable–Decay(WSD)andCheckpointBranching . . . . . 78
9.7.5 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 81
9.7.6 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 81
9.8 BatchSize . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 81
9.8.1 TheGradient‑NoiseScale . . . . . . . . . . . . . . . . . . . . . . 82
9.8.2 BatchSize,StepEfficiency,andLearning‑RateScaling . . . . . . . 84
9.8.3 EmpiricalVerification: StepstoTargetandScalingRules . . . . . . 85
9.8.4 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 91
9.8.5 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 91
9.9 ScalingUp . . . . . . . . . . . . .

## Source: `raw-material/extracted/part4-mathematics-pytorch.txt`

# Dive into Deep Learning — Appendix: Mathematics for Deep Learning (PyTorch)
# Source URL: https://d2l.ai/pdf/parts/Dive-into-Deep-Learning-mathematics-for-deep-learning-pytorch.pdf
# PDF SHA-256: 558dc150b976ccba3fd5bcfdc0f70e958b6f675be1421e014db24124dff37489
# Pages: 1048

=== PAGE 1/1048 ===
Dive into
Deep Learning
M A T H E M A T I C S  F O R  D E E P  L E A R N I N G
Alexander J Smola · Rachel Hu · Brent Werness

=== PAGE 2/1048 ===
Dive into Deep Learning,version2026.11.26.

=== PAGE 3/1048 ===
Tableofcontents
MathematicsforDeepLearning 1
33 LinearAlgebra 5
33.1 Vectors,Angles,andProjections . . . . . . . . . . . . . . . . . . . . . . 6
33.1.1 VectorsandTheirGeometry . . . . . . . . . . . . . . . . . . . . . 6
33.1.2 SubspacesandLeastSquares . . . . . . . . . . . . . . . . . . . . 11
33.1.3 SimilarityinHighDimensions . . . . . . . . . . . . . . . . . . . 16
33.1.4 HyperplanesandDecisionBoundaries . . . . . . . . . . . . . . . 20
33.1.5 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 25
33.1.6 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 25
33.2 MatricesasLinearMaps . . . . . . . . . . . . . . . . . . . . . . . . . . 27
33.2.1 LinearMaps . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 28
33.2.2 RankandInvertibility . . . . . . . . . . . . . . . . . . . . . . . . 35
33.2.3 TheDeterminant . . . . . . . . . . . . . . . . . . . . . . . . . . 41
33.2.4 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 50
33.2.5 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 50
33.3 Eigendecompositions . . . . . . . . . . . . . . . . . . . . . . . . . . . . 52
33.3.1 EigenvaluesandDiagonalization . . . . . . . . . . . . . . . . . . 53
33.3.2 SymmetricMatricesandQuadraticForms . . . . . . . . . . . . . 64
33.3.3 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 69
33.3.4 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 70
33.4 SpectrainPractice . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 71
33.4.1 LocatingandComputingEigenvalues . . . . . . . . . . . . . . . . 72
33.4.2 IterationandStability . . . . . . . . . . . . . . . . . . . . . . . . 78
33.4.3 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 83
33.4.4 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 84
33.5 SingularValueDecompositionandLow‑RankApproximation . . . . . . . 86
33.5.1 TheSingularValueDecomposition . . . . . . . . . . . . . . . . . 87
33.5.2 Low‑RankApproximation . . . . . . . . . . . . . . . . . . . . . . 94
33.5.3 SolvingLinearSystemswiththeSVD . . . . . . . . . . . . . . . . 102
33.5.4 TheSVDinDeepLearning . . . . . . . . . . . . . . . . . . . . . 107
33.5.5 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 112
33.5.6 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 112
33.6 FurtherReading . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 115
33.6.1 GeometryandLinearMaps . . . . . . . . . . . . . . . . . . . . . 115
33.6.2 EigenvaluesandSpectra . . . . . . . . . . . . . . . . . . . . . . . 116
33.6.3 LowRankBeyondtheTruncatedSVD . . . . . . . . . . . . . . . . 118
iii

=== PAGE 4/1048 ===
iv TABLE OF CONTENTS
33.6.4 Books,Courses,andNotes . . . . . . . . . . . . . . . . . . . . . . 119
34 CalculusandAutomaticDifferentiation 121
34.1 SingleVariableCalculus . . . . . . . . . . . . . . . . . . . . . . . . . . 122
34.1.1 TheDerivative . . . . . . . . . . . . . . . . . . . . . . . . . . . . 123
34.1.2 ComputingDerivatives . . . . . . . . . . . . . . . . . . . . . . . 125
34.1.3 TheMeanValueTheorem . . . . . . . . . . . . . . . . . . . . . . 128
34.1.4 GradientDescentinOneVariable . . . . . . . . . . . . . . . . . . 130
34.1.5 CurvatureandTaylorSeries . . . . . . . . . . . . . . . . . . . . . 133
34.1.6 NondifferentiablePoints . . . . . . . . . . . . . . . . . . . . . . 143
34.1.7 Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 147
34.1.8 Exercises . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 147
34.2 MultivariableCalculus . . . . . . . . . . . . . . . . . . . . . . . . . . . 150
34.2.1 PartialDerivativesandtheGradient . . . . . . . . . . . . . . . . . 151
34.2.2 TheGeometryofGradients . . . . . . . . . . . . . . . . . . . . . 153
34.2.3 TheHessian . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 157
34.2.4 ConstrainedOptimizationandLagrangeMultipliers . . . . . . . . 165
34.2.5 Summary . . . 

## Source: `raw-material/frontier-sources/arxiv-2401-00448-beyond-chinchilla.txt`

# Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws
# Lens: industry
# Source URL: https://arxiv.org/abs/2401.00448
# Raw-HTML-SHA256: 4d99b9c2ed25852347b43a5dbd2164037c7bed9d4d091fdd6c651788856d7e6b

[2401.00448] Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws
  
  
  
  
  
  
  
  
  
  
  

  
  
  

      
  
  
  
  

    Skip to main content

  
  
    
  
  
    
      
      
    
    Search
  
  
    
      
    
  
  
    Submit
    Donate
    
Log in  

  
    
      Search arXiv
      
      
      
    
    
      Press Enter to search · Advanced search
    

  

    
      

  
    
      Computer Science > Machine Learning

    

    
      arXiv:2401.00448 (cs)
    

  
    
  [Submitted on 31 Dec 2023 (v1), last revised 14 Apr 2025 (this version, v3)]

    Title:Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws

    Authors:Nikhil Sardana, Jacob Portes, Sasha Doubov, Jonathan Frankle
            View a PDF of the paper titled Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws, by Nikhil Sardana and Jacob Portes and Sasha Doubov and Jonathan Frankle

    View PDF
    HTML (experimental)

    
            Abstract:Large language model (LLM) scaling laws are empirical formulas that estimate changes in model quality as a result of increasing parameter count and training data. However, these formulas, including the popular Deepmind Chinchilla scaling laws, neglect to include the cost of inference. We modify the Chinchilla scaling laws to calculate the optimal LLM parameter count and pre-training data size to train and deploy a model of a given quality and inference demand. We conduct our analysis both in terms of a compute budget and real-world costs and find that LLM researchers expecting reasonably large inference demand (~1B requests) should train models smaller and longer than Chinchilla-optimal. Furthermore, we train 47 models of varying sizes and parameter counts to validate our formula and find that model quality continues to improve as we scale tokens per parameter to extreme ranges (up to 10,000). Finally, we ablate the procedure used to fit the Chinchilla scaling law coefficients and find that developing scaling laws only from data collected at typical token/parameter ratios overestimates the impact of additional tokens at these extreme ranges.
    

    
    
              
          Comments:
          16 pages, 7 figures, In the 41st International Conference on Machine Learning, 2024
        

          Subjects:
          
            Machine Learning (cs.LG); Computation and Language (cs.CL)
        

          Cite as:
          arXiv:2401.00448 [cs.LG]
        

        
           
          (or 
              arXiv:2401.00448v3 [cs.LG] for this version)
          
        

        
           
                        https://doi.org/10.48550/arXiv.2401.00448
              
                
                Focus to learn more
              
              
              
                                  arXiv-issued DOI via DataCite

            

          
        

    

  

    
      Submission history
 From: Nikhil Sardana [view email]                  [v1]
        Sun, 31 Dec 2023 10:53:58 UTC (2,015 KB)
            [v2]
        Thu, 18 Jul 2024 14:23:29 UTC (4,235 KB)
    [v3]
        Mon, 14 Apr 2025 10:11:13 UTC (4,253 KB)

  

  
    
    
      
      Full-text links:
      Access Paper:

      
  
View a PDF of the paper titled Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws, by Nikhil Sardana and Jacob Portes and Sasha Doubov and Jonathan Frankle
View PDF
HTML (experimental)
TeX Source
 

      view license

    

      
    Ancillary-file links:
    Ancillary files (details):

      README.md
  compute_optimal.py
  cost_calculator.py
  cost_optimal.py
  huber_optimize.py

  model_calculator.py
  trainingresults.csv
  utils.py

(3 additional files not shown)

  

    
      Additional Features

      
        Audio Summary

      
    

    
    Current browse context:

  cs.LG

  

      < prev
    
      |      
      next >
    
  

    new
     | 
    recent
     | 2024-01
  

    Change to browse by:
    
        cs
        cs.CL
    

  

    

      
        References & Citations

        
          SciX
Google Scholar

          Semantic Scholar

        
        

      

    export BibTeX citatio

## Source: `raw-material/frontier-sources/arxiv-2401-09670-distserve.txt`

# DistServe: Disaggregating Prefill and Decoding for Goodput-Optimized LLM Serving
# Lens: industry
# Source URL: https://arxiv.org/abs/2401.09670
# Raw-HTML-SHA256: 6087e937554ede0ead333b35e0fb43903d9f817100b91c970eca13132bca95bb

[2401.09670] DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving
  
  
  
  
  
  
  
  
  
  
  

  
  
  
  
  

      
  
  
  
  

    Skip to main content
  

  
  
    
  
  
    
      
      
    
    Search
  
  
    
      
    
  
  
    Submit
    Donate
    
Log in  

  
    
      Search arXiv
      
      
      
    
    
      Press Enter to search · Advanced search
    

  

    
      

  
    
      Computer Science > Distributed, Parallel, and Cluster Computing

    

    
      arXiv:2401.09670 (cs)
    

  
    
  [Submitted on 18 Jan 2024 (v1), last revised 6 Jun 2024 (this version, v3)]

    Title:DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving

    Authors:Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, Hao Zhang
            View a PDF of the paper titled DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving, by Yinmin Zhong and 7 other authors

    View PDF
    HTML (experimental)

    
            Abstract:DistServe improves the performance of large language models (LLMs) serving by disaggregating the prefill and decoding computation. Existing LLM serving systems colocate the two phases and batch the computation of prefill and decoding across all users and requests. We find that this strategy not only leads to strong prefill-decoding interferences but also couples the resource allocation and parallelism plans for both phases. LLM applications often emphasize individual latency for each phase: time to first token (TTFT) for the prefill phase and time per output token (TPOT) of each request for the decoding phase. In the presence of stringent latency requirements, existing systems have to prioritize one latency over the other, or over-provision compute resources to meet both.
DistServe assigns prefill and decoding computation to different GPUs, hence eliminating prefill-decoding interferences. Given the application's TTFT and TPOT requirements, DistServe co-optimizes the resource allocation and parallelism strategy tailored for each phase. DistServe also places the two phases according to the serving cluster's bandwidth to minimize the communication caused by disaggregation. As a result, DistServe significantly improves LLM serving performance in terms of the maximum rate that can be served within both TTFT and TPOT constraints on each GPU. Our evaluations show that on various popular LLMs, applications, and latency requirements, DistServe can serve 7.4x more requests or 12.6x tighter SLO, compared to state-of-the-art systems, while staying within latency constraints for > 90% of requests.
    

    
    
              
          Comments:
          OSDI 2024
        

          Subjects:
          
            Distributed, Parallel, and Cluster Computing (cs.DC)
        

          Cite as:
          arXiv:2401.09670 [cs.DC]
        

        
           
          (or 
              arXiv:2401.09670v3 [cs.DC] for this version)
          
        

        
           
                        https://doi.org/10.48550/arXiv.2401.09670
              
                
                Focus to learn more
              
              
              
                                  arXiv-issued DOI via DataCite

            

          
        

    

  

    
      Submission history
 From: Yinmin Zhong [view email]                  [v1]
        Thu, 18 Jan 2024 01:03:38 UTC (141 KB)
            [v2]
        Tue, 19 Mar 2024 06:20:25 UTC (142 KB)
    [v3]
        Thu, 6 Jun 2024 15:50:51 UTC (273 KB)

  

  
    
      
      Full-text links:
      Access Paper:

      
  
View a PDF of the paper titled DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving, by Yinmin Zhong and 7 other authors
View PDF
HTML (experimental)
TeX Source
 

      
          
          view license
        

    

        
      Additional Features

      
        Audio Summary

      
    

    
    Current browse context:

  cs.DC

  

      < prev
    
      |      
      next >
    
  

    new
     | 
    recent
     | 2024-01
  

    Change to browse by:
    
        c

## Source: `raw-material/frontier-sources/arxiv-2402-01032-transformers-vs-ssm-copying.txt`

# Repeat After Me: Transformers are Better than State Space Models at Copying
# Lens: academia
# Source URL: https://arxiv.org/abs/2402.01032
# Raw-HTML-SHA256: 7962ebead957eabd7c59e634d1bcfd5897c456e932597c5d7fd266d071834469

[2402.01032] Repeat After Me: Transformers are Better than State Space Models at Copying
  
  
  
  
  
  
  
  
  
  
  

  
  
  

      
  
  
  
  

    Skip to main content

  
  
    
  
  
    
      
      
    
    Search
  
  
    
      
    
  
  
    Submit
    Donate
    
Log in  

  
    
      Search arXiv
      
      
      
    
    
      Press Enter to search · Advanced search
    

  

    
      

  
    
      Computer Science > Machine Learning

    

    
      arXiv:2402.01032 (cs)
    

  
    
  [Submitted on 1 Feb 2024 (v1), last revised 3 Jun 2024 (this version, v2)]

    Title:Repeat After Me: Transformers are Better than State Space Models at Copying

    Authors:Samy Jelassi, David Brandfonbrener, Sham M. Kakade, Eran Malach
            View a PDF of the paper titled Repeat After Me: Transformers are Better than State Space Models at Copying, by Samy Jelassi and 3 other authors

    View PDF
    HTML (experimental)

    
            Abstract:Transformers are the dominant architecture for sequence modeling, but there is growing interest in models that use a fixed-size latent state that does not depend on the sequence length, which we refer to as "generalized state space models" (GSSMs). In this paper we show that while GSSMs are promising in terms of inference-time efficiency, they are limited compared to transformer models on tasks that require copying from the input context. We start with a theoretical analysis of the simple task of string copying and prove that a two layer transformer can copy strings of exponential length while GSSMs are fundamentally limited by their fixed-size latent state. Empirically, we find that transformers outperform GSSMs in terms of efficiency and generalization on synthetic tasks that require copying the context. Finally, we evaluate pretrained large language models and find that transformer models dramatically outperform state space models at copying and retrieving information from context. Taken together, these results suggest a fundamental gap between transformers and GSSMs on tasks of practical interest.
    

    
    
      
          Subjects:
          
            Machine Learning (cs.LG); Artificial Intelligence (cs.AI); Computation and Language (cs.CL)
        

          Cite as:
          arXiv:2402.01032 [cs.LG]
        

        
           
          (or 
              arXiv:2402.01032v2 [cs.LG] for this version)
          
        

        
           
                        https://doi.org/10.48550/arXiv.2402.01032
              
                
                Focus to learn more
              
              
              
                                  arXiv-issued DOI via DataCite

            

          
        

    

  

    
      Submission history
 From: Samy Jelassi [view email]                  [v1]
        Thu, 1 Feb 2024 21:44:11 UTC (2,337 KB)
    [v2]
        Mon, 3 Jun 2024 22:22:15 UTC (2,409 KB)

  

  
    
      
      Full-text links:
      Access Paper:

      
  
View a PDF of the paper titled Repeat After Me: Transformers are Better than State Space Models at Copying, by Samy Jelassi and 3 other authors
View PDF
HTML (experimental)
TeX Source
 

      
          
          view license
        

    

        
      Additional Features

      
        Audio Summary

      
    

    
    Current browse context:

  cs.LG

  

      < prev
    
      |      
      next >
    
  

    new
     | 
    recent
     | 2024-02
  

    Change to browse by:
    
        cs
        cs.AI
        cs.CL
    

  

    

      
        References & Citations

        
          SciX
Google Scholar

          Semantic Scholar

        
        

      

    export BibTeX citation
    Loading...

    
        
            BibTeX formatted citation

            ×
        

        
            loading...
        

        
            Data provided by: 
            
        

    

  Bookmark

    
  
  
    
  

  

  

  
    Bibliographic Tools
    
      Bibliographic and Citation Tools

      
        
          
            
              
              
              Bibliographic Explorer Toggle
            
          

          
            Bibliographic Explorer (What is the Explorer?)
 

## Source: `raw-material/frontier-sources/arxiv-2403-07974-livecodebench.txt`

# LiveCodeBench: Holistic and Contamination Free Evaluation of LLMs for Code
# Lens: benchmark
# Source URL: https://arxiv.org/abs/2403.07974
# Raw-HTML-SHA256: 89fce622b5717145123e215947cbd8e14fafbef92438e7193006fec974b5fff8

[2403.07974] LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code
  
  
  
  
  
  
  
  
  
  
  

  
  
  
  
  

      
  
  
  
  

    Skip to main content
  

  
  
    
  
  
    
      
      
    
    Search
  
  
    
      
    
  
  
    Submit
    Donate
    
Log in  

  
    
      Search arXiv
      
      
      
    
    
      Press Enter to search · Advanced search
    

  

    
      

  
    
      Computer Science > Software Engineering

    

    
      arXiv:2403.07974 (cs)
    

  
    
  [Submitted on 12 Mar 2024 (v1), last revised 6 Jun 2024 (this version, v2)]

    Title:LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code

    Authors:Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, Ion Stoica
            View a PDF of the paper titled LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code, by Naman Jain and 9 other authors

    View PDF
    HTML (experimental)

    
            Abstract:Large Language Models (LLMs) applied to code-related applications have emerged as a prominent field, attracting significant interest from both academia and industry. However, as new and improved LLMs are developed, existing evaluation benchmarks (e.g., HumanEval, MBPP) are no longer sufficient for assessing their capabilities. In this work, we propose LiveCodeBench, a comprehensive and contamination-free evaluation of LLMs for code, which continuously collects new problems over time from contests across three competition platforms, namely LeetCode, AtCoder, and CodeForces. Notably, our benchmark also focuses on a broader range of code related capabilities, such as self-repair, code execution, and test output prediction, beyond just code generation. Currently, LiveCodeBench hosts four hundred high-quality coding problems that were published between May 2023 and May 2024. We have evaluated 18 base LLMs and 34 instruction-tuned LLMs on LiveCodeBench. We present empirical findings on contamination, holistic performance comparisons, potential overfitting in existing benchmarks as well as individual model comparisons. We will release all prompts and model completions for further community analysis, along with a general toolkit for adding new scenarios and model
    

    
    
              
          Comments:
          Website - this https URL
        

          Subjects:
          
            Software Engineering (cs.SE); Computation and Language (cs.CL); Machine Learning (cs.LG)
        

          Cite as:
          arXiv:2403.07974 [cs.SE]
        

        
           
          (or 
              arXiv:2403.07974v2 [cs.SE] for this version)
          
        

        
           
                        https://doi.org/10.48550/arXiv.2403.07974
              
                
                Focus to learn more
              
              
              
                                  arXiv-issued DOI via DataCite

            

          
        

    

  

    
      Submission history
 From: Naman Jain [view email]                  [v1]
        Tue, 12 Mar 2024 17:58:04 UTC (6,890 KB)
    [v2]
        Thu, 6 Jun 2024 17:41:21 UTC (7,772 KB)

  

  
    
      
      Full-text links:
      Access Paper:

      
  
View a PDF of the paper titled LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code, by Naman Jain and 9 other authors
View PDF
HTML (experimental)
TeX Source
 

      
          
          view license
        

    

        
      Additional Features

      
        Audio Summary

      
    

    
    Current browse context:

  cs.SE

  

      < prev
    
      |      
      next >
    
  

    new
     | 
    recent
     | 2024-03
  

    Change to browse by:
    
        cs
        cs.CL
        cs.LG
    

  

    

      
        References & Citations

        
          SciX
Google Scholar

          Semantic Scholar

        
        

      

    export BibTeX citation
    Loading...

    
        
            BibTeX formatted citation

            ×
        

        
            loading...
        

        
            Data p
