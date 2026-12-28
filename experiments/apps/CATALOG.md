# Application catalogue for the real-host experiments

Fifty entries: **35 real applications** and **15 calibration probes**, generated
from `catalog.json`. The provenance audit is in `PROVENANCE.md`: **6 verified,**
**24 modelled from a real system, 4 unsupported, 1 implementation only**. No row
reproduces a published per-task latency, so every numeric cell is modelled or
measured on our hardware.

All six **verified** applications are implemented in the twin: S09, S10, S15,
S41, S46, S47. S08 is implemented twin and live.

| id | application | category | shape | tasks | compute | payload | effort | provenance | source | status |
| --- | --- | --- | --- | ---: | --- | ---: | --- | --- | --- | --- |
| S07 | HapticTeleop4 | Micro & control-plane | serial | 4 | 1-8 ms/task | 64 kB | S | **partial** | Aijaz et al., IEEE Wireless Comm. 2016 (5G haptics, ~1 ms loop) + Kehoe et al., IEEE T-ASE 2015 (cloud robotics survey); 4-task graph modelled |  |
| S08 | SurveillanceCascade9 | Perception & media | layered | 9 | 0.002-63 ms/task (measured, 113 ms total) | 3.0 MB | M | **partial** | VideoStorm (NSDI 2017), Chameleon (SIGCOMM 2018); the cheap-prefilter cascade is NoScope (PVLDB 2017) / Filter Forward, not theirs | live+twin |
| S09 | CameraCapturePipeline6 | Perception & media | layered | 6 | 0.23-17 ms/task (measured, 38 ms total) | 11.7 MB | M | **verified** | Ragan-Kelley et al., Halide, PLDI 2013: 'Camera pipeline' of 32 functions, 14-49 ms; 6-task abstraction modelled | implemented |
| S10 | SplitInference5 | Perception & media | serial | 5 | 0.43-51 ms/task (measured, 74 ms total) | 784 kB | M | **verified** | Kang et al., Neurosurgeon, ASPLOS 2017; Drolia et al., Cachier, ICDCS 2017 (caching, not splitting) | implemented |
| S11 | IndustrialInspection8 | Perception & media | fan-out | 8 | 11-900 ms/task | 4.0 MB | M | **partial** | Bergmann et al., MVTec AD, CVPR 2019: a dataset, not an inspection line; 8 tasks and 4 MB tiles modelled |  |
| S12 | FrameFingerprint4 | Perception & media | chain | 4 | 0.1-12 ms/task | 5.0 MB | M | **partial** | implementation only: perceptual-hash chain, no source |  |
| S13 | ThumbnailFanout6 | Perception & media | fork-join | 6 | 0.4-7.8 ms/task | 2.0 MB | M | **partial** | implementation only: thumbnail fan-out, no source |  |
| S14 | MultiRegionScan8 | Perception & media | fork-join | 8 | 25 ms/branch | 5.0 MB | M | **partial** | implementation only: parallel edge-detection branches, no source |  |
| S15 | CloudGameLoop6 | Interactive & real-time | fork-join | 6 | 0.21-40 ms/task (measured, 63 ms total) | 7.9 MB | M | **verified** | Lee et al., Outatime, MobiSys 2015; Liu et al., Firefly, USENIX ATC 2020 (multi-user VR) | implemented |
| S16 | SpeechAssistant6 | Interactive & real-time | serial | 6 | 4-800 ms/task | 512 kB | M | **partial** | Cuervo et al., MAUI, MobiSys 2010 (speech translation offload); Gabriel (MobiSys 2014) is OCR/face/object, not speech |  |
| S17 | ARHeadPoseOffload7 | Interactive & real-time | layered | 7 | 1.5-620 ms/task | 5.9 MB | M | **partial** | Chen et al., MARVEL, SenSys 2018 (local inertial tracking + cloud vision); timings modelled |  |
| S18 | WindowedAnomaly6 | Interactive & real-time | fork-join | 6 | 0.1-25 ms/task | 1.0 MB | M | **partial** | implementation only: sliding-window anomaly detector, no source |  |
| S19 | BlobAudit5 | Data & payload pipelines | chain | 5 | 0.16-11.6 ms/task (measured, 16 ms total) | 5.0 MB | S | **partial** | synthetic composition of content-addressed storage primitives (restic-style) | implemented |
| S20 | LogScan4 | Data & payload pipelines | chain | 4 | 0.1-8 ms/task | 4.0 MB | S | **partial** | synthetic composition of log-ingest primitives (grok-style) |  |
| S21 | ArchiveSeal4 | Data & payload pipelines | chain | 4 | 0.1-51 ms/task | 5.0 MB | S | **partial** | synthetic composition of OCI image-layer primitives (gzip, digest, manifest) |  |
| S22 | TextIndex4 | Data & payload pipelines | chain | 4 | 0.1-115 ms/task | 2.0 MB | S | **partial** | synthetic composition of inverted-index primitives (Lucene-style) |  |
| S23 | SensorJoin6 | Data & payload pipelines | fork-join | 6 | 0.1-13 ms/task | 2.0 MB | M | **partial** | synthetic composition of streaming-join primitives (Flink-style) |  |
| S24 | XorParitySeal7 | Data & payload pipelines | fork-join | 7 | 0.1-4 MB/task | 4.0 MB | S | **partial** | synthetic composition of XOR erasure-coding primitives (HDFS EC) |  |
| S25 | QueryBatchJoin6 | Data & payload pipelines | fork-join | 6 | 0.5-13 ms/task | 2.0 MB | S | **unsupported** | synthetic composition, no source |  |
| S33 | ParallelWide8 | Fork-join & parallel spread | fan-out | 8 | 700 ms/task | 64 kB | M | **unsupported** | experiment-designed fused-path adversary |  |
| S34 | Fork2Heavy | Fork-join & parallel spread | fork-join | 8 | 300 ms/task | 4.0 MB | M | **unsupported** | experiment-designed fused-path adversary |  |
| S35 | MapReduce12 | Fork-join & parallel spread | map-reduce | 13 | 2 s/map | 2.0 MB | L | **partial** | Dean & Ghemawat, OSDI 2004 (class); 12 maps of 2 s modelled |  |
| S36 | FedAvgRound8 | Distributed learning & aggregation | independent | 8 | 0.43-33 ms/task (measured, 210 ms total) | 4.0 MB | M | **partial** | McMahan et al., AISTATS 2017 + Lai et al., OSDI 2021; client count and round time modelled | implemented |
| S37 | SplitNN4 | Distributed learning & aggregation | serial | 4 | 60-420 ms/task | 784 kB | M | **partial** | Vepakomma et al. 2018 + Gupta & Raskar, JNCA 2018; stage times modelled |  |
| S38 | FedNASSearch7 | Distributed learning & aggregation | layered | 7 | 8-2100 ms/task | 2.0 MB | L | **partial** | He et al., FedNAS (CVPR 2020 workshop) + FedML; 16 clients, per-round time modelled |  |
| S39 | SecAggDP5 | Distributed learning & aggregation | fork-join | 5 | 45-360 ms/task | 3.3 MB | M | **partial** | Bonawitz et al., CCS 2017: four rounds, 1024 users, ~3.5 MB masked; flattened and modelled |  |
| S40 | CityAirQuality7 | Sensing, mobility & safety | fork-join | 7 | 5-300 ms/task | 256 kB | M | **partial** | CityPulse 2016 (IEEE Access) + SmartSantander 2014 (Comput. Netw.); air-quality fusion is modelled: CityPulse's pollution stream is a mockup |  |
| S41 | WearableECG6 | Sensing, mobility & safety | serial | 6 | 0.23-24 ms/task (measured, 30 ms total) | 40 kB | M | **verified** | Hannun et al., Nature Medicine 2019 (preprint arXiv:1707.01836); per-stage timings modelled | implemented |
| S42 | PdMVibration6 | Sensing, mobility & safety | fan-out | 6 | 20-260 ms/task | 768 kB | M | **partial** | C-MAPSS (Saxena et al., PHM 2008): cycle-level tabular data; spectral branches modelled |  |
| S43 | NILMDisagg5 | Sensing, mobility & safety | layered | 5 | 15-200 ms/task | 512 kB | M | **partial** | Hart, Proc. IEEE 1992: class verified; sparse-decoding stages modelled |  |
| S44 | EtlSerial5 | Sensing, mobility & safety | serial | 5 | 3-36 ms/task | 1.0 MB | S | **implementation only** | implementation only |  |
| S45 | V2XPerception8 | Sensing, mobility & safety | layered | 8 | 8-520 ms/task | 1.5 MB | M | **partial** | OpenCDA (ITSC 2021): cooperative perception never latency-measured; pipeline modelled |  |
| S46 | UAVSurveyFlight6 | Sensing, mobility & safety | fan-out | 6 | 0.42-87 ms/task (measured, 123 ms total) | 6.0 MB | M | **verified** | Vasisht et al., NSDI 2017, §7.3 (orthomosaic on the gateway); tile fan-out modelled | implemented |
| S47 | SurtracTraffic5 | Sensing, mobility & safety | serial | 5 | 0.73-37 ms/task (measured, 114 ms total) | 32 kB | S | **verified** | Smith et al., ICAPS 2013 (Surtrac, deployed Pittsburgh); ~1 s cycle, per-stage times modelled | implemented |
| S48 | PHIStream8 | Security & tail-stress | fork-join | 8 | 60-200 ms/task | 2.0 MB | M | **unsupported** | this paper's W3 extended, no external source |  |

## Probes (15)

| id | probe | what it locates |
| --- | --- | --- |
| S01 | MicroChain4 | The paper's unidentifiable anchor: placement cannot move the clock. |
| S02 | MicroIndependent6 | Zero edges: removes the declared-latency artefact and tests the additive model form alone. |
| S03 | MicroChain16 | Task count separated from task size: 15 handoffs at fixed compute. |
| S04 | MicroHalfMs | Probes the 0.1-1 ms interior where E3's two model forms disagree in 16 of 40 cells. |
| S05 | MicroAmp1MB | Separates compute-attributable from byte-attributable placement range. |
| S06 | MicroTierFrozen | A mask pins every task to the two edge actors: range and admissibility collapse together. |
| S26 | GemmLadder4 | A 200x compute span at zero payload; replaces the busy-wait task. |
| S27 | SortLadder4 | Zero-payload identification: the cleanest floor test there is. |
| S28 | CryptoSeal6 | Five orders of magnitude in one chain, from a hash to a key derivation. |
| S29 | FloatLoop4 | Scale it by a counter; the cheapest way to sweep across the bracket. |
| S30 | RegexSweep4 | Recompute versus move on the same 1 MB buffer. |
| S31 | ShardHashGather8 | Six equal branches: an exact 6-actor spread, stdlib only. |
| S32 | MatrixBatchJoin7 | Imbalance by construction: the makespan is the largest branch. |
| S49 | ParetoChain6 | Heavy-tailed durations: the case the quantile fallback exists for. |
| S50 | BurstyFleet | Poisson arrivals plus a SIEM injection at snapshot+delta: an RTT-sized race window. |
