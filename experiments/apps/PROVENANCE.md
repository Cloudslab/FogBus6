# Provenance audit of the application catalogue

Every "real application" row in `CATALOG.md` makes a claim: *this application
class is used, as described, in a real system or a published study*. This file
tests that claim row by row against the primary sources. It documents which rows correspond directly to published application topologies,
which rows model real application classes with calibrated parameters, and which
rows serve as synthetic structural probes.

**Method.** Three independent auditors, one per category batch, were given the
catalogue row (name, claimed source, shape, task count, compute, payload) and
asked to find the primary source, say what it actually does with that workload,
judge whether our row matches its shape, and classify the deployment status. The
verdict rule was strict:

| verdict | meaning |
| --- | --- |
| **verified** | the primary source describes this application class with at least its shape, and the place can be named |
| **partial** | the class is real but our row models it rather than reproducing published parameters, or only a secondary source exists |
| **unsupported** | no primary source uses this class as described |
| **implementation only** | the row never claimed a source; the primitive is real but the composition is ours |

## The tally

| verdict | rows |
| --- | --- |
| **verified** (the source describes this application class) | **6**  -  S09, S10, S15, S41, S46, S47 |
| **partial** (the class is real, our row models it) | **24** |
| **unsupported** (no source) | **4**  -  S25, S33, S34, S48 |
| **implementation only** (never claimed a source) | **1**  -  S44 |

The six verified rows are the paper's external-validity argument, and they are
deliberately different deployments: a camera image-signal pipeline (Halide), a
split DNN inference (Neurosurgeon), cloud gaming (Outatime), a wearable ECG
classifier (Hannun et al.), a farm UAV survey gateway (FarmBeats), and an
operational traffic-signal controller (Surtrac, deployed in Pittsburgh).

**A finding that applies to the whole table:** not one row reproduces a published
per-task latency. Every compute and payload cell is a modelled or measured (on
our hardware) parameter, whatever the provenance of the application class. The
numeric columns must therefore be labelled modelled in the paper even where the
workload is verified.

---

## Batch C: sensing, mobility and safety (S40–S48)

| id | source | what it actually does | matches our row? | deployment | verdict |
| --- | --- | --- | --- | --- | --- |
| S40 CityAirQuality7 | Puiu et al., *CityPulse*, IEEE Access 4:1086–1108, 2016, `10.1109/ACCESS.2016.2541999`; Sánchez et al., *SmartSantander*, Comput. Netw. 61:217–238, 2014, `10.1016/j.bjp.2013.12.020` | CityPulse's demonstrated use case is a Travel Planner over live traffic and parking; its pollution stream is an explicitly generated **mockup**. SmartSantander is a testbed, not a pipeline. | **no**  -  neither has air-quality fusion | research prototype | **partial** |
| S41 WearableECG6 | Hannun, Rajpurkar et al., *Cardiologist-level arrhythmia detection … ambulatory ECGs*, Nature Medicine 25:65–69, 2019, `10.1038/s41591-018-0268-3` (preprint arXiv:1707.01836) | A 34-layer CNN maps a single-lead wearable ECG to 14 rhythm classes over >50k patients. | **partly**  -  serial signal-to-decision matches; the 6-task split and per-stage timings are not published | research prototype | **verified** |
| S42 PdMVibration6 | Saxena et al., *Damage propagation modeling for aircraft engine run-to-failure simulation*, PHM 2008, `10.1109/PHM.2008.4711414` | Publishes run-to-failure trajectories: per-cycle **tabular** snapshots of 21 sensor columns  -  no vibration waveform. | **no**  -  there is nothing spectral in C-MAPSS; the FFT branches are ours | benchmark only (dataset) | **partial** |
| S43 NILMDisagg5 | Hart, *Nonintrusive appliance load monitoring*, Proc. IEEE 80(12):1870–1891, 1992, `10.1109/5.192069` | Disaggregates total household load from one meter via step changes and appliance state models. | **partly**  -  the chain is real; sparse FFT plus joint decoding is a later method | research prototype | **partial** |
| S44 EtlSerial5 | none | A serial parse/normalise/filter/sort/write chain with no parallel edges. | n/a  -  no source claimed | synthetic | implementation only |
| S45 V2XPerception8 | Xu et al., *OpenCDA*, ITSC 2021, `10.1109/ITSC48978.2021.9564825` | CARLA+SUMO co-simulation; its evaluation is a 20 Hz platooning study. Cooperative perception exists as a module and is **never latency-measured**. | **no**  -  the 8-task 8–520 ms pipeline is ours | benchmark only (simulator) | **partial** |
| S46 UAVSurveyFlight6 | Vasisht et al., *FarmBeats*, **NSDI '17**, pp. 515–529 | Gateway plans wind-assisted UAV flights and assembles orthomosaics locally (§7.3: 14 min per orthomosaic); six-month deployment on two farms. | **partly**  -  survey and mosaic match; the source's mosaic is one long job, not six parallel tiles | research prototype, six-month deployment | **verified** |
| S47 SurtracTraffic5 | Smith et al., *Smart Urban Signal Networks: Initial Application of SURTRAC*, ICAPS 2013, `10.1609/icaps.v23i1.13594` | Decentralised schedule-driven control; each intersection replans in a rolling horizon "as frequently as once per second"; nine-intersection Pittsburgh field pilot. | **partly**  -  the chain matches; the published cycle is ~1 s, not 5–60 ms | **operational** (Pittsburgh pilot) | **verified** |
| S48 PHIStream8 | none  -  this paper's own W3, extended | Not a published medical system. | n/a | synthetic | **unsupported** as a provenance claim |

**Primary-source attribution notes (S40-S48):** FarmBeats is NSDI '17, not SenSys '17;
the ECG source is Hannun et al. 2019 with Rajpurkar second, not "Rajpurkar 2017";
CityPulse is 2016, not 2015; C-MAPSS is data, not a pipeline; OpenCDA never
measures cooperative-perception latency.

**Rows that must be relabelled as modelled rather than cited:** S44 and S48 (no
external source); S40, S42 and S45 (the source exists but does not do this).

---


## Batch B: payload pipelines, adversaries and distributed learning (S19–S39)

| id | source | what the source actually does | matches our row? | deployment | verdict |
| --- | --- | --- | --- | --- | --- |
| S19 BlobAudit5 | none claimed; product evidence: restic design (chunk, SHA-256 name, compress, snapshot, re-hash on verify) | Content-addressed storage primitives are real; the 5-task parse/filter chain is ours. | partly | synthetic | **partial** |
| S20 LogScan4 | none; product evidence: Elasticsearch grok ingest processor | Regex field extraction into named fields; grouping happens later in aggregation. | partly | synthetic | **partial** |
| S21 ArchiveSeal4 | none; spec evidence: OCI Image Spec (layers tar+gzip, digest, manifest) | gzip, content digest and manifest are exactly OCI; the counts and timings are ours. | yes in kind | synthetic | **partial** |
| S22 TextIndex4 | none; product evidence: Apache Lucene IndexWriter | Tokenise and build an inverted index; top-k is query-time, not index-time. | partly | synthetic | **partial** |
| S23 SensorJoin6 | none; product evidence: Apache Flink interval joins | Streaming keyed joins with state; the three payload-weighted branches are ours. | partly | synthetic | **partial** |
| S24 XorParitySeal7 | none; spec evidence: HDFS erasure coding XOR-2-1-1024k | Two data cells plus one XOR parity cell; recovery by XOR. | yes in kind | synthetic | **partial** |
| S25 QueryBatchJoin6 | none | Four filters behind one parse is our plan; no query-engine attribution. | no | synthetic | **unsupported** |
| S33 ParallelWide8 | none (experiment) | Designed adversary, not a workload. | n/a | synthetic | **unsupported** |
| S34 Fork2Heavy | none (experiment) | Designed adversary for fusion contention. | n/a | synthetic | **unsupported** |
| S35 MapReduce12 | Dean & Ghemawat, *MapReduce*, OSDI 2004 | M map tasks over splits, R reducers; 1 TB sort on ~1800 machines in 891 s. | partly  -  the class is theirs, 12 maps of 2 s are ours | benchmark | **partial** |
| S36 FedAvgRound8 | McMahan et al., AISTATS 2017, arXiv:1602.05629; Lai et al., Oort, OSDI 2021 | FedAvg: 100 MNIST clients, C=0.1, E=5, 1.66M-param model, ~4 MB CIFAR CNN, rounds not wall-clock. Oort: 1.3k participants, 100/round. | partly  -  update-then-average right; 6 clients and 220 ms are ours | research prototype | **partial** |
| S37 SplitNN4 | Vepakomma et al., arXiv:1812.00564 (2018); Gupta & Raskar, JNCA 2018 | Client trains to a cut layer, sends activations, server returns gradients; 0.15/0.03 TFlops per client. | partly  -  a 4-task chain flattens the two transfers per round | research prototype | **partial** |
| S38 FedNASSearch7 | He et al., FedNAS, CVPR 2020 workshop, arXiv:2004.08546; FedML, arXiv:2007.13518 | 16 clients + 1 server, non-IID CIFAR-10, aggregate weights and architecture, 50 rounds in <5 h. | partly  -  7 tasks and 2 MB are ours; a searched net is 1.93M params (7.7 MB) | research prototype | **partial** |
| S39 SecAggDP5 | Bonawitz et al., CCS 2017, `10.1145/3133956.3133982` | Four rounds (advertise, share, masked inputs, unmask), 1024 users, 2^20 16-bit values (2 MB), 1.73× expansion (~3.5 MB masked). | partly  -  four rounds flattened into 5 fork-join tasks; our 1 MB payload is too small | research prototype | **partial** |

**Relabel as synthetic composition:** S19–S25, S33 and S34. Their operations are
standard primitives and their counts, payloads and timings were chosen for the
placement test, not taken from a system. S33 and S34 belong with the probes, not
with the applications. S35's *class* is published; its 12 maps of 2 s are ours.

**What the learning papers publish, and what we can therefore replace:** FedAvg
gives 100 clients with 10 per round and a ~4 MB CIFAR CNN, but no wall-clock round
time; Oort gives 1.3k participants with 100 per round; FedNAS gives 16 clients and
1.93M parameters in ≤360 s per round; SecAgg gives 1024 users, 2 MB inputs and
~3.5 MB of masked shares over four rounds, but no latency. **Counts and model
sizes are replaceable; times are not**  -  none of the four publishes a per-stage or
per-round wall-clock latency, so every timing in these rows stays modelled.

## Batch A: perception and interactive (S07–S18)

| id | source | what the source actually does | matches our row? | deployment | verdict |
| --- | --- | --- | --- | --- | --- |
| S07 HapticTeleop4 | Kehoe et al., *A Survey of Research on Cloud Robotics and Automation*, IEEE T-ASE 2015, `10.1109/TASE.2014.2376492`; Aijaz et al., *Realizing the Tactile Internet*, IEEE Wireless Comm. 2016, `10.1109/MWC.2016.1500157RP` | Kehoe surveys cloud robotics, teleoperation as background; Aijaz specifies 5G haptics with a ~1 ms loop. | **no**  -  one 1 ms loop is specified, not a four-task graph | research prototype | **partial** |
| S08 SurveillanceCascade9 | Zhang et al., *VideoStorm*, NSDI 2017; Jiang et al., *Chameleon*, SIGCOMM 2018, `10.1145/3230543.3230574` | VideoStorm runs thousands of queries on live streams over 101 Azure machines; Chameleon adapts NN configurations per feed. | **partly**  -  live analytics matches, but **neither has a cheap-prefilter cascade**; that shape is NoScope (PVLDB 2017) / Filter Forward | research prototype, operational cameras | **partial** |
| S09 CameraCapturePipeline6 | Ragan-Kelley et al., *Halide*, PLDI 2013, `10.1145/2491956.2462176` | Evaluates a "Camera pipeline" of 32 functions / 22 stencils from a hand-tuned ISP, 14–49 ms on CPU. | **partly**  -  camera ISP is right; 32 functions vs our 6, and "mobile" is inferred | operational class, benchmark evidence | **verified** |
| S10 SplitInference5 | Kang et al., *Neurosurgeon*, ASPLOS 2017, `10.1145/3037697.3037698`; Drolia et al., *Cachier*, **ICDCS 2017**, `10.1109/ICDCS.2017.94` | Neurosurgeon partitions inference at a layer boundary, trading activation traffic against compute; Cachier **caches** recognition results at the edge  -  it does not split a DNN. | **yes** for the Neurosurgeon split; Cachier provides edge result caching | research prototype | **verified** |
| S11 IndustrialInspection8 | Bergmann et al., *MVTec AD*, CVPR 2019, `10.1109/CVPR.2019.00982` | A 5354-image, 15-category anomaly-detection dataset from industrial inspection. | **partly**  -  real inspection data; no pipeline, fan-out or 4 MB tile | benchmark only (dataset) | **partial** |
| S12 FrameFingerprint4 | none | Perceptual hash over a frame. | n/a | synthetic | **partial** |
| S13 ThumbnailFanout6 | none | Three thumbnail branches plus a mosaic. | n/a | synthetic | **partial** |
| S14 MultiRegionScan8 | none | Five Canny branches on one actor. | n/a | synthetic | **partial** |
| S15 CloudGameLoop6 | Lee et al., *Outatime*, MobiSys 2015, `10.1145/2742647.2742656`; Liu et al., *Firefly*, **USENIX ATC 2020** | Outatime renders in the cloud and streams frames, hiding RTT by speculation; Firefly streams server-side VR to 15 phones. | **partly**  -  render-then-stream matches; Firefly is VR, not gaming | research prototype | **verified** |
| S16 SpeechAssistant6 | Ha et al., *Gabriel*, MobiSys 2014, `10.1145/2594368.2594383`; Cuervo et al., *MAUI*, MobiSys 2010, `10.1145/1814433.1814441` | Gabriel offloads Glass **OCR/face/object recognition** and has no speech stage; MAUI offloads a speech translation app. | **no**  -  the VAD plus acoustic chain is neither | research prototype | **partial** |
| S17 ARHeadPoseOffload7 | Chen et al., *MARVEL*, **SenSys 2018**, `10.1145/3274783.3274834` | Tracks locally with inertial sensors and optical flow, offloading images to cloud visual tracking. | **partly**  -  sensor tick plus remote vision fits; the timings are ours, and Outatime is not an AR system | research prototype | **partial** |
| S18 WindowedAnomaly6 | none | Sliding-window anomaly detector. | n/a | synthetic | **partial** |

**Primary-source attribution notes (S07-S18):** Cachier is ICDCS 2017 and caches results
rather than splitting a DNN; Firefly is USENIX ATC 2020 multi-user VR, not NSDI
2018 cloud gaming; MARVEL is SenSys 2018, not MobiCom 2018; Gabriel is OCR/face/
object recognition, not speech; Kehoe 2015 is a cloud-robotics survey, not a
tactile-internet source; VideoStorm and Chameleon do **not** implement a cheap
prefilter cascade (NoScope and Filter Forward do); MVTec AD is a dataset, not an
inspection line; Halide's camera pipeline is a desktop benchmark, not a mobile
deployment; Outatime is cloud gaming, not AR.

