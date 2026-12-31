# Copyright 2019-2020 CERN and copyright holders of ALICE O2.
# See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
# All rights not expressly granted are reserved.
#
# This software is distributed under the terms of the GNU General Public
# License v3 (GPL Version 3), copied verbatim in the file "COPYING".
#
# In applying this license CERN does not waive the privileges and immunities
# granted to it by virtue of its status as an Intergovernmental Organization
# or submit itself to any jurisdiction.
o2_add_library(Framework
               SOURCES src/AnalysisHelpers.cxx
                       src/AlgorithmSpec.cxx
                       src/ArrowSupport.cxx
                       src/ArrowTableSlicingCache.cxx
                       src/AnalysisDataModel.cxx
                       src/AnalysisSupportHelpers.cxx
                       src/AnalysisTask.cxx
                       src/ASoA.cxx
                       src/ASoAHelpers.cxx
                       src/AsyncQueue.cxx
                       src/AnalysisDataModelHelpers.cxx
                       src/BoostOptionsRetriever.cxx
                       src/CallbacksPolicy.cxx
                       src/ChannelConfigurationPolicy.cxx
                       src/ChannelMatching.cxx
                       src/ChannelConfigurationPolicyHelpers.cxx
                       src/ChannelSpecHelpers.cxx
                       src/CCDBParamSpec.cxx
                       src/CommandInfo.cxx
                       src/CommonDataProcessors.cxx
                       src/CommonServices.cxx
                       src/CommonMessageBackends.cxx
                       src/CommonDriverServices.cxx
                       src/ControlWebSocketHandler.cxx
                       src/CompletionPolicy.cxx
                       src/CompletionPolicyHelpers.cxx
                       src/ComputingQuotaEvaluator.cxx
                       src/ComputingResourceHelpers.cxx
                       src/ConfigContext.cxx
                       src/ControlService.cxx
                       src/ControlServiceHelpers.cxx
                       src/ControlWebSocketHandler.cxx
                       src/DispatchPolicy.cxx
                       src/DataSender.cxx
                       src/DataProcessingStats.cxx
                       src/DataProcessingStates.cxx
                       src/DefaultsHelpers.cxx
                       src/DomainInfoHeader.cxx
                       src/EmptyFragment.cxx
                       src/ProcessingPoliciesHelpers.cxx
                       src/ConfigParamDiscovery.cxx
                       src/ConfigParamStore.cxx
                       src/ConfigParamsHelper.cxx
                       src/ConfigParamRegistry.cxx
                       src/ChannelParamSpec.cxx
                       src/DDSConfigHelpers.cxx
                       src/DataAllocator.cxx
                       src/DataDescriptorMatcher.cxx
                       src/DataDescriptorQueryBuilder.cxx
                       src/DataProcessingDevice.cxx
                       src/DataProcessingHeader.cxx
                       src/DataProcessingHelpers.cxx
                       src/DataProcessorSpecHelpers.cxx
                       src/DataProcessorMatchers.cxx
                       src/DataProcessingContext.cxx
                       src/DataRefUtils.cxx
                       src/SourceInfoHeader.cxx
                       src/DataProcessor.cxx
                       src/DataRelayer.cxx
                       src/SlotArena.cxx
                       src/CompletedSlots.cxx
                       src/OutboundQueue.cxx
                       src/SlotPool.cxx
                       src/DataRelayerHelpers.cxx
                       src/DataSpecUtils.cxx
                       src/DeviceConfigInfo.cxx
                       src/DevicesManager.cxx
                       src/DeviceMetricsInfo.cxx
                       src/DeviceMetricsHelper.cxx
                       src/DeviceSpec.cxx
                       src/DeviceController.cxx
                       src/DeviceSpecHelpers.cxx
                       src/DeviceStateHelpers.cxx
                       src/DPLMonitoringBackend.cxx
                       src/DriverControl.cxx
                       src/DriverClient.cxx
                       src/DriverInfo.cxx
                       src/Expressions.cxx
                       src/FairMQDeviceProxy.cxx
                       src/FairMQResizableBuffer.cxx
                       src/FairOptionsRetriever.cxx
                       src/FragmentToBatch.cxx
                       src/ConfigurationOptionsRetriever.cxx
                       src/FreePortFinder.cxx
                       src/GraphvizHelpers.cxx
                       src/MermaidHelpers.cxx
                       src/HTTPParser.cxx
                       src/IndexBuilderHelpers.cxx
                       src/InputRecord.cxx
                       src/InputRouteHelpers.cxx
                       src/InputSpan.cxx
                       src/InputSpec.cxx
                       src/OutputSpec.cxx
                       src/LifetimeHelpers.cxx
                       src/LocalRootFileService.cxx
                       src/RootConfigParamHelpers.cxx
                       src/StringContext.cxx
                       src/LogParsingHelpers.cxx
                       src/MessageContext.cxx
                       src/Metric2DViewIndex.cxx
                       src/SimpleOptionsRetriever.cxx
                       src/O2ControlHelpers.cxx
                       src/O2ControlLabels.cxx
                       src/CommonLabels.cxx
                       src/O2ControlParameters.cxx
                       src/O2DataModelHelpers.cxx
                       src/OutputSpec.cxx
                       src/OptionsHelpers.cxx
                       src/PropertyTreeHelpers.cxx
                       src/ProcessingContext.cxx
                       src/Plugin.cxx
                       src/PluginManager.cxx
                       src/RateLimiter.cxx
                       src/ResourcesMonitoringHelper.cxx
                       src/ResourcePolicy.cxx
                       src/ResourcePolicyHelpers.cxx
                       src/RootArrowFilesystem.cxx
                       src/SendingPolicy.cxx
                       src/ServiceRegistry.cxx
                       src/ServiceRegistryRef.cxx
                       src/ServiceSpec.cxx
                       src/SimpleResourceManager.cxx
                       src/SimpleRawDeviceService.cxx
                       src/StreamOperators.cxx
                       src/StreamContext.cxx
                       src/TMessageSerializer.cxx
                       src/TableBuilder.cxx
                       src/TableConsumer.cxx
                       src/TopologyPolicy.cxx
                       src/TopologyPolicyHelpers.cxx
                       src/TextDriverClient.cxx
                       src/TimesliceIndex.cxx
                       src/TimingHelpers.cxx
                       src/DataOutputDirector.cxx
                       src/Task.cxx
                       src/Array2D.cxx
                       src/Variant.cxx
                       src/VariantJSONHelpers.cxx
                       src/ExpressionJSONHelpers.cxx
		       src/IndexJSONHelpers.cxx
                       src/VariantPropertyTreeHelpers.cxx
                       src/WorkflowCustomizationHelpers.cxx
                       src/WorkflowHelpers.cxx
                       src/WorkflowSerializationHelpers.cxx
                       src/WorkflowSpec.cxx
                       src/WSDriverClient.cxx
                       src/runDataProcessing.cxx
                       src/ExternalFairMQDeviceProxy.cxx
                       src/HistogramSpec.cxx
                       src/HistogramRegistry.cxx
                       src/StepTHn.cxx
                       src/Base64.cxx
                       src/DPLWebSocket.cxx
                       src/StatusWebSocketHandler.cxx
                       src/TimerParamSpec.cxx
               TARGETVARNAME targetName
               PRIVATE_INCLUDE_DIRECTORIES ${CMAKE_CURRENT_LIST_DIR}/src
               PUBLIC_LINK_LIBRARIES AliceO2::Configuration
                                     AliceO2::Monitoring
                                     CURL::libcurl
                                     FairMQ::FairMQ
                                     ROOT::Tree
                                     ROOT::Hist
                                     O2::FrameworkFoundation
                                     O2::CommonConstants
                                     O2::Headers
                                     O2::MemoryResources
                                     O2::PCG
                                     O2::X9
                                     RapidJSON::RapidJSON
                                     Arrow::arrow_shared
                                     ArrowDataset::arrow_dataset_shared
                                     $<$<TARGET_EXISTS:ArrowCompute::arrow_compute_shared>:ArrowCompute::arrow_compute_shared>
                                     Microsoft.GSL::GSL
                                     O2::FrameworkLogger
                                     Gandiva::gandiva_shared
                                     LibUV::LibUV
                                     )

# To get the necessary include for the MC status codes. Needs to be public, for instance O2Physics heavily depends on Framework
target_include_directories(${targetName} PUBLIC $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/DataFormats/simulation/include>)

o2_target_root_dictionary(Framework
                          HEADERS include/Framework/StepTHn.h
                                  include/Framework/CompactTHnSparse.h
                          LINKDEF src/StepTHnLinkDef.h)

# o2::test::* support classes for unit tests, kept out of production libO2Framework.
o2_add_library(FrameworkTestSupport
               SOURCES test/TestClasses.cxx
               PUBLIC_LINK_LIBRARIES O2::Framework)
o2_target_root_dictionary(FrameworkTestSupport
                          HEADERS test/TestClasses.h
                          LINKDEF test/TestClassesLinkDef.h)

add_executable(o2-test-framework-core
              test/test_AlgorithmSpec.cxx
              test/test_AnalysisTask.cxx
              test/test_AnalysisDataModel.cxx
              test/test_AsyncQueue.cxx
              test/test_ASoA.cxx
              test/test_ASoAHelpers.cxx
              test/test_BoostOptionsRetriever.cxx
              test/test_ConfigurationOptionsRetriever.cxx
              test/test_ChannelSpecHelpers.cxx
              test/test_CheckTypes.cxx
              test/test_CompactTHnSparse.cxx
              test/test_CompletionPolicy.cxx
              test/test_ComputingResourceHelpers.cxx
              test/test_ComputingQuotaEvaluator.cxx
              test/test_Concepts.cxx
              test/test_ControlServiceHelpers.cxx
              test/test_ConfigParamDiscovery.cxx
              test/test_ConfigParamStore.cxx
              test/test_ConfigParamRegistry.cxx
              test/test_DataDescriptorMatcher.cxx
              test/test_DataDescriptorQueryBuilder.cxx
              test/test_DataProcessingStats.cxx
              test/test_DataProcessingStates.cxx
              test/test_DataProcessorSpec.cxx
              test/test_DataRefUtils.cxx
              test/test_DataRelayer.cxx
              test/test_DeviceConfigInfo.cxx
              test/test_DeviceMetricsInfo.cxx
              test/test_DeviceSpec.cxx
              test/test_DeviceSpecHelpers.cxx
              test/test_DeviceStateHelpers.cxx
              test/test_Expressions.cxx
              test/test_ExternalFairMQDeviceProxy.cxx
              test/test_FairMQOptionsRetriever.cxx
              test/test_FairMQResizableBuffer.cxx
              test/test_FairMQ.cxx
              test/test_ForwardInputs.cxx
              test/test_FrameworkDataFlowToDDS.cxx
              test/test_FrameworkDataFlowToO2Control.cxx
              test/test_Graphviz.cxx
              test/test_GroupSlicer.cxx
              test/test_HistogramRegistry.cxx
              test/test_HTTPParser.cxx
              test/test_IndexBuilder.cxx
              test/test_InputRecord.cxx
              test/test_InputRecordWalker.cxx
              test/test_DataModelViews.cxx
              test/test_InputSpan.cxx
              test/test_ObjectCache.cxx
              test/test_InputSpec.cxx
              test/test_LifetimeHelpers.cxx
              test/test_LogParsingHelpers.cxx
              test/test_Mermaid.cxx
              test/test_MessageSet.cxx
              test/test_MultipartIngress.cxx
              test/test_OptionsHelpers.cxx
              test/test_OverrideLabels.cxx
              test/test_O2DataModelHelpers.cxx
              test/test_RootConfigParamHelpers.cxx
              test/test_ResourcesMonitoringHelpers.cxx
              test/test_Services.cxx
              test/test_CompletedSlots.cxx
              test/test_OutboundQueue.cxx
              test/test_SlotPool.cxx
              test/test_SlotArena.cxx
              test/test_StringHelpers.cxx
              test/test_StaticFor.cxx
              test/test_TableSpawner.cxx
              test/test_TMessageSerializer.cxx
              test/test_TableBuilder.cxx
              test/test_TimeParallelPipelining.cxx
              test/test_TimesliceIndex.cxx
              test/test_TypeTraits.cxx
              test/test_TypeToTaskName.cxx
              test/test_TopologyPolicies.cxx
              test/test_Variants.cxx
              test/test_WorkflowHelpers.cxx
              test/test_WorkflowSerialization.cxx
              test/test_DataOutputDirector.cxx
              test/unittest_SimpleOptionsRetriever.cxx
              test/unittest_DataSpecUtils.cxx
            )
target_link_libraries(o2-test-framework-core PRIVATE O2::Framework)
target_link_libraries(o2-test-framework-core PRIVATE O2::FrameworkTestSupport)
target_link_libraries(o2-test-framework-core PRIVATE O2::Catch2)

get_filename_component(outdir ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/../tests ABSOLUTE)
set_property(TARGET o2-test-framework-core PROPERTY RUNTIME_OUTPUT_DIRECTORY ${outdir})

add_test(NAME framework:core COMMAND o2-test-framework-core --skip-benchmarks)

o2_add_test(AlgorithmWrapper NAME test_Framework_test_AlgorithmWrapper
            SOURCES test/test_AlgorithmWrapper.cxx
            COMPONENT_NAME Framework
            LABELS framework
            PUBLIC_LINK_LIBRARIES O2::Framework)

o2_add_test(Timers NAME test_Framework_test_Timers
            SOURCES test/test_Timers.cxx
            COMPONENT_NAME Framework
            LABELS framework
            PUBLIC_LINK_LIBRARIES O2::Framework)

o2_add_executable(framework-ao2d-to-ao3d
            SOURCES test/o2AO2DToAO3D.cxx
            PUBLIC_LINK_LIBRARIES O2::Framework)

# FIXME: make this a proper test, when it actually does not hang.
o2_add_executable(test-framework-ConsumeWhenAllOrdered
            SOURCES test/test_ConsumeWhenAllOrdered.cxx
            PUBLIC_LINK_LIBRARIES O2::Framework)

o2_add_test(ConsumeWhenAllOrderedGap NAME test_Framework_test_ConsumeWhenAllOrderedGap
            SOURCES test/test_ConsumeWhenAllOrderedGap.cxx
            COMPONENT_NAME Framework
            LABELS framework workflow
            PUBLIC_LINK_LIBRARIES O2::Framework
            TIMEOUT 30
            NO_BOOST_TEST
            TARGETVARNAME consumeWhenAllOrderedGap
            COMMAND_LINE_ARGS ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --run --shm-segment-size 20000000)
add_test(NAME test_Framework_test_ConsumeWhenAllOrderedGapPool
         COMMAND $<TARGET_FILE:${consumeWhenAllOrderedGap}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --run --shm-segment-size 20000000)
set_tests_properties(test_Framework_test_ConsumeWhenAllOrderedGapPool PROPERTIES
                     LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_THREADPOOL_SIZE=4")
# The gap still there when the end of stream arrives.
add_test(NAME test_Framework_test_ConsumeWhenAllOrderedGapAtEoS
         COMMAND $<TARGET_FILE:${consumeWhenAllOrderedGap}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --producer-sleep-ms 0 --run --shm-segment-size 20000000)
set_tests_properties(test_Framework_test_ConsumeWhenAllOrderedGapAtEoS PROPERTIES LABELS "framework;workflow" TIMEOUT 30)
add_test(NAME test_Framework_test_ConsumeWhenAllOrderedGapAtEoSPool
         COMMAND $<TARGET_FILE:${consumeWhenAllOrderedGap}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --producer-sleep-ms 0 --run --shm-segment-size 20000000)
set_tests_properties(test_Framework_test_ConsumeWhenAllOrderedGapAtEoSPool PROPERTIES
                     LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_THREADPOOL_SIZE=4")
# The gap in the last data from upstream, with the end of stream.
add_test(NAME test_Framework_test_ConsumeWhenAllOrderedGapAtTail
         COMMAND $<TARGET_FILE:${consumeWhenAllOrderedGap}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --producer-sleep-ms 0 --gap 19 --run --shm-segment-size 20000000)
set_tests_properties(test_Framework_test_ConsumeWhenAllOrderedGapAtTail PROPERTIES LABELS "framework;workflow" TIMEOUT 30 FAIL_REGULAR_EXPRESSION "never processed")
add_test(NAME test_Framework_test_ConsumeWhenAllOrderedGapAtTailPool
         COMMAND $<TARGET_FILE:${consumeWhenAllOrderedGap}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --producer-sleep-ms 0 --gap 19 --run --shm-segment-size 20000000)
set_tests_properties(test_Framework_test_ConsumeWhenAllOrderedGapAtTailPool PROPERTIES
                     LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_THREADPOOL_SIZE=4" FAIL_REGULAR_EXPRESSION "never processed")
# No data at all for the first timeslices, behind a relay which announces past them before its data, with fewer slots than timeslices.
add_test(NAME test_Framework_test_ConsumeWhenAllOrderedGapAtHead
         COMMAND $<TARGET_FILE:${consumeWhenAllOrderedGap}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --producer-sleep-ms 0 --relay-ms 20 --leading-gap 2 --gap 100 --run --shm-segment-size 20000000)
set_tests_properties(test_Framework_test_ConsumeWhenAllOrderedGapAtHead PROPERTIES
                     LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_DEFAULT_PIPELINE_LENGTH=8" FAIL_REGULAR_EXPRESSION "never processed")
add_test(NAME test_Framework_test_ConsumeWhenAllOrderedGapAtHeadPool
         COMMAND $<TARGET_FILE:${consumeWhenAllOrderedGap}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --producer-sleep-ms 0 --relay-ms 20 --leading-gap 2 --gap 100 --run --shm-segment-size 20000000)
set_tests_properties(test_Framework_test_ConsumeWhenAllOrderedGapAtHeadPool PROPERTIES
                     LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_THREADPOOL_SIZE=4;DPL_DEFAULT_PIPELINE_LENGTH=8" FAIL_REGULAR_EXPRESSION "never processed")

o2_add_test(SuppressionGenerator NAME test_Framework_test_SuppressionGenerator
            SOURCES test/test_SuppressionGenerator.cxx
            COMPONENT_NAME Framework
            LABELS framework
            PUBLIC_LINK_LIBRARIES O2::Framework)

o2_add_test(O2DatabasePDG NAME test_Framework_test_O2DatabasePDG
            SOURCES test/test_O2DatabasePDG.cxx
            COMPONENT_NAME Framework
            LABELS framework
            PUBLIC_LINK_LIBRARIES O2::Framework O2::FrameworkPhysicsSupport)

o2_add_executable(crashing-workflow
            SOURCES test/test_CrashingWorkflow.cxx
            COMPONENT_NAME Framework
            PUBLIC_LINK_LIBRARIES O2::Framework)

# All the tests which require ROOT to work
add_executable(o2-test-framework-root
               test/test_Root2ArrowTable.cxx
               )
target_link_libraries(o2-test-framework-root PRIVATE O2::Framework)
target_link_libraries(o2-test-framework-root PRIVATE O2::Catch2)
target_link_libraries(o2-test-framework-root PRIVATE ROOT::ROOTDataFrame)
target_link_libraries(o2-test-framework-root PRIVATE ROOT::ROOTNTuple)
set_property(TARGET o2-test-framework-root PROPERTY RUNTIME_OUTPUT_DIRECTORY ${outdir})
add_test(NAME framework:root COMMAND o2-test-framework-root --skip-benchmarks)
add_test(NAME framework:crash COMMAND  sh -e -c "PATH=${CMAKE_RUNTIME_OUTPUT_DIRECTORY}:$PATH ${CMAKE_CURRENT_LIST_DIR}/test/test_AllCrashTypes.sh")

add_executable(o2-test-framework-infologger
               test/test_InfoLogger.cxx)
target_link_libraries(o2-test-framework-infologger PRIVATE O2::Framework)
target_link_libraries(o2-test-framework-infologger PRIVATE AliceO2::InfoLogger)
target_link_libraries(o2-test-framework-infologger PRIVATE O2::Catch2)
set_property(TARGET o2-test-framework-infologger
             PROPERTY RUNTIME_OUTPUT_DIRECTORY ${outdir})
add_test(NAME framework:infologger COMMAND o2-test-framework-infologger)

o2_add_executable(dpl-null-sink
                  SOURCES src/o2NullSink.cxx
                  PUBLIC_LINK_LIBRARIES O2::Framework
                  TARGETVARNAME nullSink
                 )

o2_add_executable(dpl-run
                  SOURCES src/dplRun.cxx
                  PUBLIC_LINK_LIBRARIES O2::Framework
                  )

# benchmarks

foreach(b
        DataDescriptorMatcher
        DataRelayer
        Stack
        DeviceMetricsInfo
        InputRecord
        TableBuilder
        WorkflowHelpers
        ASoA
        ASoAHelpers
        EventMixing
        HistogramRegistry
        ExternalFairMQDeviceProxies
        )
  o2_add_executable(benchmark-${b}
                    SOURCES test/benchmark_${b}.cxx
                    COMPONENT_NAME Framework
                    IS_BENCHMARK
                    PUBLIC_LINK_LIBRARIES O2::Framework benchmark::benchmark)
endforeach()

o2_add_executable(benchmark-ShmemVsMemfd
                  SOURCES test/benchmark_ShmemVsMemfd.cxx
                  COMPONENT_NAME Framework
                  IS_BENCHMARK
                  PUBLIC_LINK_LIBRARIES O2::Framework FairMQ::FairMQ)

# #####################################################@

foreach(w
        CallbackService
        RegionInfoCallbackService
        DanglingInputs
        DanglingOutputs
        StaggeringWorkflow
        Forwarding
        ParallelPipeline
        ParallelProducer
        PipelinedSourceEndOfStream
        QuitWhileStarting
        SlowConsumer
        SlowProducerWithWildCard
        SimpleDataProcessingDevice01
        SimpleStatefulProcessing01
        SimpleStringProcessing
        SimpleTimer
        SimpleWildcard
        SimpleWildcard02
        SingleDataSource
        Task
        TimerForwardingEndOfStream
        TimerWithDataLoad
        ExternalFairMQDeviceWorkflow
        VariablePayloadSequenceWorkflow
        DataDescriptorMatcherWorkflow
        )
  o2_add_test(${w} NAME test_Framework_test_${w}
              SOURCES test/test_${w}.cxx
              COMPONENT_NAME Framework
              LABELS framework workflow
              PUBLIC_LINK_LIBRARIES O2::Framework
              TIMEOUT 30
              NO_BOOST_TEST
              COMMAND_LINE_ARGS ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --run --shm-segment-size 20000000)
endforeach()

o2_add_test(MuxedProcessors NAME test_Framework_test_MuxedProcessors
            SOURCES test/test_MuxedProcessors.cxx
            COMPONENT_NAME Framework
            LABELS framework workflow
            PUBLIC_LINK_LIBRARIES O2::Framework
            TIMEOUT 30
            NO_BOOST_TEST
            TARGETVARNAME muxedProcessors
            COMMAND_LINE_ARGS ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --run --shm-segment-size 20000000)

o2_add_test(DataAllocator NAME test_Framework_test_DataAllocator
            SOURCES test/test_DataAllocator.cxx
            COMPONENT_NAME Framework
            LABELS framework workflow
            PUBLIC_LINK_LIBRARIES O2::Framework O2::FrameworkTestSupport
            TIMEOUT 30
            NO_BOOST_TEST
            COMMAND_LINE_ARGS ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --run --shm-segment-size 20000000)

if (BUILD_TESTING)
# TODO: DanglingInput test not working for the moment [ERROR] Unable to relay
# part. [WARN] Incoming data is already obsolete, not relaying.
set_property(TEST test_Framework_test_DanglingInputs PROPERTY DISABLED TRUE)
# The ended lane never produces its timeslices, so the ordered consumers must not report them as dropped,
# but they must report a timeframe really missing on the live lane, or dropped by a device upstream.
set_property(TEST test_Framework_test_PipelinedSourceEndOfStream PROPERTY FAIL_REGULAR_EXPRESSION "CRITICAL\\] Some Lifetime::Timeframe data got dropped")
# Once its timeframe input ended, a timer input must not move the oldest possible timeslice to wall-clock time.
set_property(TEST test_Framework_test_TimerForwardingEndOfStream PROPERTY FAIL_REGULAR_EXPRESSION "CRITICAL\\] Some Lifetime::Timeframe data got dropped")
foreach(missing direct relayed)
  add_test(NAME test_Framework_test_PipelinedSourceEndOfStream_${missing}
           COMMAND O2test-framework-PipelinedSourceEndOfStream ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --run --shm-segment-size 20000000 --missing ${missing})
  set_tests_properties(test_Framework_test_PipelinedSourceEndOfStream_${missing} PROPERTIES LABELS "framework;workflow" TIMEOUT 30
                       PASS_REGULAR_EXPRESSION "ordered-${missing}\\]: [^ ]*CRITICAL\\] Some Lifetime::Timeframe data got dropped starting at 20[^0-9]")
endforeach()
# The timer ticks must also reach a device under data load whose computation runs on a thread pool.
add_test(NAME test_Framework_test_TimerWithDataLoad_pool
         COMMAND O2test-framework-TimerWithDataLoad ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --run --shm-segment-size 20000000)
set_tests_properties(test_Framework_test_TimerWithDataLoad_pool PROPERTIES LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT DPL_THREADPOOL_SIZE=4)

# The same workflow, with two of its data processors sharing a device.
add_test(NAME test_Framework_test_MuxedProcessorsShared
         COMMAND $<TARGET_FILE:${muxedProcessors}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --run --shm-segment-size 20000000)
set_tests_properties(test_Framework_test_MuxedProcessorsShared PROPERTIES
                     LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_MUX_PROCESSORS=processor,consumer")
# Three of them, with an edge in and an edge out.
add_test(NAME test_Framework_test_MuxedProcessorsChain
         COMMAND $<TARGET_FILE:${muxedProcessors}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --chain --run --shm-segment-size 20000000)
set_tests_properties(test_Framework_test_MuxedProcessorsChain PROPERTIES
                     LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_MUX_PROCESSORS=processor,relay,consumer")
# A member which does not keep up, so that what is sent to it within the
# device piles up beyond what the edge holds.
add_test(NAME test_Framework_test_MuxedProcessorsBackpressure
         COMMAND $<TARGET_FILE:${muxedProcessors}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --chain --slow relay --run --shm-segment-size 20000000)
set_tests_properties(test_Framework_test_MuxedProcessorsBackpressure PROPERTIES
                     LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_MUX_PROCESSORS=processor,relay,consumer")
# One callback sends more to another member than the edge holds.
add_test(NAME test_Framework_test_MuxedProcessorsBurst
         COMMAND $<TARGET_FILE:${muxedProcessors}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --chain --burst 20 --run --shm-segment-size 20000000)
set_tests_properties(test_Framework_test_MuxedProcessorsBurst PROPERTIES
                     LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_MUX_PROCESSORS=processor,relay,consumer")
# Only data processors labelled shareable can share a device.
add_test(NAME test_Framework_test_MuxedProcessorsNotShareable
         COMMAND $<TARGET_FILE:${muxedProcessors}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --not-shareable --run --shm-segment-size 20000000)
set_tests_properties(test_Framework_test_MuxedProcessorsNotShareable PROPERTIES
                     LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_MUX_PROCESSORS=processor,consumer"
                     PASS_REGULAR_EXPRESSION "Cannot run consumer in a shared device: it is not labelled shareable")
# One which asks for its end of stream ends alone: what follows it still ends as
# usual, and so does what sends to it, whether in the same device or not.
add_test(NAME test_Framework_test_MuxedProcessorsStop
         COMMAND $<TARGET_FILE:${muxedProcessors}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --stop-after 100 --run --shm-segment-size 20000000)
set_tests_properties(test_Framework_test_MuxedProcessorsStop PROPERTIES
                     LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_MUX_PROCESSORS=processor,consumer"
                     PASS_REGULAR_EXPRESSION "MUXTEST consumer count=100 " FAIL_REGULAR_EXPRESSION "MUXTEST [a-z]+ expected")
add_test(NAME test_Framework_test_MuxedProcessorsStopChain
         COMMAND $<TARGET_FILE:${muxedProcessors}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --chain --stop-after 50 --run --shm-segment-size 20000000)
set_tests_properties(test_Framework_test_MuxedProcessorsStopChain PROPERTIES
                     LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_MUX_PROCESSORS=processor,relay,consumer"
                     PASS_REGULAR_EXPRESSION "MUXTEST processor count=200 " FAIL_REGULAR_EXPRESSION "MUXTEST [a-z]+ expected")
# One which is ready to quit does not stop the processing of the others. With a
# pool and a slow consumer, so that it still has messages when processor ends.
add_test(NAME test_Framework_test_MuxedProcessorsQuit
         COMMAND $<TARGET_FILE:${muxedProcessors}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --quit-at-eos --slow consumer --run --shm-segment-size 20000000)
set_tests_properties(test_Framework_test_MuxedProcessorsQuit PROPERTIES
                     LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_MUX_PROCESSORS=processor,consumer;DPL_THREADPOOL_SIZE=4"
                     PASS_REGULAR_EXPRESSION "MUXTEST consumer count=200 " FAIL_REGULAR_EXPRESSION "MUXTEST [a-z]+ expected")
# The callbacks about the device reach all its data processors.
add_test(NAME test_Framework_test_MuxedProcessorsCallbacks
         COMMAND $<TARGET_FILE:${muxedProcessors}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --check-callbacks --run --shm-segment-size 20000000)
set_tests_properties(test_Framework_test_MuxedProcessorsCallbacks PROPERTIES
                     LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_MUX_PROCESSORS=processor,consumer"
                     PASS_REGULAR_EXPRESSION "MUXTEST consumer count=200 " FAIL_REGULAR_EXPRESSION "MUXTEST [a-z]+ expected")
# What relay sends to the shared device and gets from it would block both.
add_test(NAME test_Framework_test_MuxedProcessorsCycle
         COMMAND $<TARGET_FILE:${muxedProcessors}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --chain --run --shm-segment-size 20000000)
set_tests_properties(test_Framework_test_MuxedProcessorsCycle PROPERTIES
                     LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_MUX_PROCESSORS=processor,consumer"
                     PASS_REGULAR_EXPRESSION "Cannot share devices: processor,consumer -> relay -> processor,consumer")
# Each sees the options it would see in a device of its own: that is the first of each pair.
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/muxed-options.json [[{"processor": {"shared": "p", "number": "3"}, "consumer": {"shared": "c", "number": "4", "extra": "e"}}]])
foreach(group "" "processor,consumer")
  string(REPLACE "processor,consumer" "Shared" suffix "${group}")
  add_test(NAME test_Framework_test_MuxedProcessorsOptionsDefault${suffix}
           COMMAND $<TARGET_FILE:${muxedProcessors}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --run --shm-segment-size 20000000
                   --expect-options "processor: one 1 false,consumer: two 2 false none,")
  add_test(NAME test_Framework_test_MuxedProcessorsOptionsGlobal${suffix}
           COMMAND $<TARGET_FILE:${muxedProcessors}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --run --shm-segment-size 20000000
                   --number 5 --extra "a b" --expect-options "processor: one 5 false,consumer: two 5 false a b,")
  add_test(NAME test_Framework_test_MuxedProcessorsOptionsGroup${suffix}
           COMMAND $<TARGET_FILE:${muxedProcessors}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --run --shm-segment-size 20000000
                   --processor "--shared x" --consumer "--shared 'y z' --number 7 --flag" --expect-options "processor: x 1 false,consumer: y z 7 true none,")
  add_test(NAME test_Framework_test_MuxedProcessorsOptionsBackend${suffix}
           COMMAND $<TARGET_FILE:${muxedProcessors}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --run --shm-segment-size 20000000
                   --configuration json://${CMAKE_CURRENT_BINARY_DIR}/muxed-options.json --expect-options "processor: p 3 false,consumer: c 4 false e,")
  foreach(options Default Global Group Backend)
    set_tests_properties(test_Framework_test_MuxedProcessorsOptions${options}${suffix} PROPERTIES
                         LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_MUX_PROCESSORS=${group}"
                         PASS_REGULAR_EXPRESSION "MUXTEST consumer count=200 " FAIL_REGULAR_EXPRESSION "MUXTEST [a-z]+ expected")
  endforeach()
endforeach()
# A device runs one executable, so it cannot have data processors of two.
add_test(NAME test_Framework_test_MuxedProcessorsPiped
         COMMAND sh -c "$<TARGET_FILE:${muxedProcessors}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} | $<TARGET_FILE:${nullSink}> --name null --dataspec x:TST/OUT/0 --labels null:shareable ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --run --shm-segment-size 20000000")
set_tests_properties(test_Framework_test_MuxedProcessorsPiped PROPERTIES
                     LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_MUX_PROCESSORS=processor,null"
                     PASS_REGULAR_EXPRESSION "Cannot run null in the same device as processor: .*null-sink instead of .*MuxedProcessors")
# Two of the same one can share, whichever comes last in the pipe.
add_test(NAME test_Framework_test_MuxedProcessorsPipedShared
         COMMAND sh -c "$<TARGET_FILE:${muxedProcessors}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} | $<TARGET_FILE:${nullSink}> --name null --dataspec x:TST/OUT/0 ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --run --shm-segment-size 20000000")
set_tests_properties(test_Framework_test_MuxedProcessorsPipedShared PROPERTIES
                     LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_MUX_PROCESSORS=processor,consumer"
                     PASS_REGULAR_EXPRESSION "MUXTEST consumer count=200 " FAIL_REGULAR_EXPRESSION "MUXTEST [a-z]+ expected")
# Four of them, each with as many streams as the pool has threads.
add_test(NAME test_Framework_test_MuxedProcessorsFourPool
         COMMAND $<TARGET_FILE:${muxedProcessors}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --chain --run --shm-segment-size 20000000)
set_tests_properties(test_Framework_test_MuxedProcessorsFourPool PROPERTIES
                     LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_MUX_PROCESSORS=processor,relay,consumer,sink;DPL_THREADPOOL_SIZE=4"
                     PASS_REGULAR_EXPRESSION "MUXTEST sink count=200 " FAIL_REGULAR_EXPRESSION "MUXTEST [a-z]+ expected")
# A service of the device which only those after the first need.
add_test(NAME test_Framework_test_MuxedProcessorsExtraService
         COMMAND $<TARGET_FILE:${muxedProcessors}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --chain --extra-service --run --shm-segment-size 20000000)
set_tests_properties(test_Framework_test_MuxedProcessorsExtraService PROPERTIES
                     LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_MUX_PROCESSORS=processor,relay,consumer"
                     PASS_REGULAR_EXPRESSION "MUXTEST consumer count=200 " FAIL_REGULAR_EXPRESSION "MUXTEST [a-z]+ expected")
# Only one has the services of an analysis task, be it the first or not; and both send tables.
foreach(group "processor,consumer" "consumer,processor")
  string(REPLACE "," "" suffix "${group}")
  foreach(option slicing-cache tables)
    add_test(NAME test_Framework_test_MuxedProcessors_${option}_${suffix}
             COMMAND $<TARGET_FILE:${muxedProcessors}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --${option} --run --shm-segment-size 20000000)
    set_tests_properties(test_Framework_test_MuxedProcessors_${option}_${suffix} PROPERTIES
                         LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_MUX_PROCESSORS=${group}"
                         PASS_REGULAR_EXPRESSION "MUXTEST consumer count=200 " FAIL_REGULAR_EXPRESSION "MUXTEST [a-z]+ expected")
  endforeach()
endforeach()
# What goes between two of them has no place in the ECS templates.
add_test(NAME test_Framework_test_MuxedProcessorsO2Control
         COMMAND $<TARGET_FILE:${muxedProcessors}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --o2-control muxed)
set_tests_properties(test_Framework_test_MuxedProcessorsO2Control PROPERTIES
                     LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_MUX_PROCESSORS=processor,consumer"
                     PASS_REGULAR_EXPRESSION "Cannot run consumer in a shared device with --o2-control: .*from_processor_to_consumer")
# Each has its own cache of condition objects, and is told of each new one.
add_test(NAME test_Framework_test_MuxedProcessorsCondition
         COMMAND $<TARGET_FILE:${muxedProcessors}> ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --condition --run --shm-segment-size 20000000)
set_tests_properties(test_Framework_test_MuxedProcessorsCondition PROPERTIES
                     LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_MUX_PROCESSORS=processor,consumer"
                     PASS_REGULAR_EXPRESSION "MUXTEST consumer count=200 " FAIL_REGULAR_EXPRESSION "MUXTEST [a-z]+ expected")

endif()

# A source limited to one or two timeframes in flight must not wait for a timeframe it did not announce as done.
foreach(limit 1 2)
  o2_add_test(TimeframesRateLimit${limit} NAME test_Framework_test_TimeframesRateLimit${limit}
              SOURCES test/test_TimeframesRateLimit.cxx
              COMPONENT_NAME Framework
              LABELS framework workflow
              PUBLIC_LINK_LIBRARIES O2::Framework
              TIMEOUT 30
              NO_BOOST_TEST
              COMMAND_LINE_ARGS ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --run --shm-segment-size 20000000 --timeframes-rate-limit ${limit} --timeframes-rate-limit-ipcid 7310${limit})
  if (BUILD_TESTING)
    # The sink must also report what it consumed on a thread pool after the oldest possible timeslice arrived.
    add_test(NAME test_Framework_test_TimeframesRateLimit${limit}_pool
             COMMAND O2test-framework-TimeframesRateLimit${limit} ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --run --shm-segment-size 20000000 --timeframes-rate-limit ${limit} --timeframes-rate-limit-ipcid 7311${limit})
    set_tests_properties(test_Framework_test_TimeframesRateLimit${limit}_pool PROPERTIES LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT DPL_THREADPOOL_SIZE=2)
    # Nor may it miss what it consumed when another of its inputs ends.
    foreach(threads 0 2)
      add_test(NAME test_Framework_test_TimeframesRateLimit${limit}_second_source_pool${threads}
               COMMAND O2test-framework-TimeframesRateLimit${limit} ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --run --shm-segment-size 20000000 --second-source --timeframes-rate-limit ${limit} --timeframes-rate-limit-ipcid 732${threads}${limit})
      set_tests_properties(test_Framework_test_TimeframesRateLimit${limit}_second_source_pool${threads} PROPERTIES LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT DPL_THREADPOOL_SIZE=${threads})
      # The same when the sink shares its device, and is not the first there.
      add_test(NAME test_Framework_test_TimeframesRateLimit${limit}_shared_pool${threads}
               COMMAND O2test-framework-TimeframesRateLimit${limit} ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --run --shm-segment-size 20000000 --timeframes-rate-limit ${limit} --sink-ipcid 733${threads}${limit})
      set_tests_properties(test_Framework_test_TimeframesRateLimit${limit}_shared_pool${threads} PROPERTIES LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_THREADPOOL_SIZE=${threads};DPL_MUX_PROCESSORS=consumer,sink")
      add_test(NAME test_Framework_test_TimeframesRateLimit${limit}_shared_second_source_pool${threads}
               COMMAND O2test-framework-TimeframesRateLimit${limit} ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --run --shm-segment-size 20000000 --second-source --timeframes-rate-limit ${limit} --sink-ipcid 734${threads}${limit})
      set_tests_properties(test_Framework_test_TimeframesRateLimit${limit}_shared_second_source_pool${threads} PROPERTIES LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_THREADPOOL_SIZE=${threads};DPL_MUX_PROCESSORS=relay,sink")
    endforeach()
    # What a member could not look at before the oldest possible timeslice arrived must be dropped as well.
    foreach(threads 0 2)
      add_test(NAME test_Framework_test_TimeframesRateLimit${limit}_shared_incomplete_pool${threads}
               COMMAND O2test-framework-TimeframesRateLimit${limit} ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --run --shm-segment-size 20000000 --incomplete --timeframes-rate-limit ${limit} --sink-ipcid 736${threads}${limit})
      set_tests_properties(test_Framework_test_TimeframesRateLimit${limit}_shared_incomplete_pool${threads} PROPERTIES LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_THREADPOOL_SIZE=${threads};DPL_MUX_PROCESSORS=busy-relay,consumer" PASS_REGULAR_EXPRESSION "Sent all 10 timeframes")
    endforeach()
    # Here the consumer comes second: its DomainInfoUpdated callback must get its own services.
    add_test(NAME test_Framework_test_TimeframesRateLimit${limit}_shared_sink_first
             COMMAND O2test-framework-TimeframesRateLimit${limit} ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS} --run --shm-segment-size 20000000 --timeframes-rate-limit ${limit} --sink-ipcid 7350${limit})
    set_tests_properties(test_Framework_test_TimeframesRateLimit${limit}_shared_sink_first PROPERTIES LABELS "framework;workflow" TIMEOUT 30 ENVIRONMENT "DPL_MUX_PROCESSORS=sink,consumer")
  endif()
endforeach()

# specific tests which needs command line options
o2_add_test(
  ProcessorOptions NAME test_Framework_test_ProcessorOptions
  SOURCES test/test_ProcessorOptions.cxx
  COMPONENT_NAME Framework
  LABELS framework workflow
  TIMEOUT 60
  PUBLIC_LINK_LIBRARIES O2::Framework
  NO_BOOST_TEST
  COMMAND_LINE_ARGS
    --global-config require-me --run ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS}
    # Note: with group switch, process 'consumer' will only parse the group arguments
    --consumer
    "--global-config consumer-config --local-option hello-aliceo2 --a-boolean3 --an-int2 20 --a-double2 22. --an-int64-2 50000000000000"
  )

# the test is compiled from the ExternalFairMQDeviceWorkflow test and run with
# command line option to include the output proxy
o2_add_test(
  ExternalFairMQOutputProxyWorkflow NAME test_Framework_test_ExternalFairMQOutputProxyWorkflow
  SOURCES test/test_ExternalFairMQDeviceWorkflow.cxx
  COMPONENT_NAME Framework
  LABELS framework workflow
  TIMEOUT 60
  PUBLIC_LINK_LIBRARIES O2::Framework
  NO_BOOST_TEST
  COMMAND_LINE_ARGS
    --proxy-mode all --run ${DPL_WORKFLOW_TESTS_EXTRA_OPTIONS}
  )
