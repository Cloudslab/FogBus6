"""Catalogue and Alibaba v2018 live applications: work kinds and bounded plans.

The container side cannot import ``fogbus6_core``, so the tables below mirror
``fogbus6_core.executor.catalogue.work_plan`` and the continuum workload specs
(``W2``, ``W3``, ``CATALOGUE``, and ``ALIBABA_LIVE_WORKLOADS``). Drift tests
verify 0.0 ms compute drift, 0-byte edge payload drift, and 1-to-1 task-name
bijection between ``fogbus6_core`` and these tables.

Every ``TASK_TABLE`` entry stores ``(kind, size, repeats)`` such that peak
per-executor working buffer allocation stays strictly ``<= 24 MiB`` while
executing ``repeats`` iterations delivers 100% of declared compute work.
"""

import hashlib
import json as jsonlib

import numpy as np

from .base import BaseTask

_MAX_CACHE_BYTES = 23_000_000
_BASE = {}

#: live task name -> (work kind, work size, repeats)
TASK_TABLE = {
    # W2 VideoOcrPipeline6
    'W2_video_ingest': ('capture', 22941176, 34),
    'W2_frame_decode': ('filter', 7200000, 5),
    'W2_object_detect': ('conv', 833, 9),
    'W2_ocr_infer': ('matmul', 1182, 4),
    'W2_result_fusion': ('reduce', 1480556, 18),
    'W2_alert_dispatch': ('json', 1507500, 2),

    # W3 MedicalStreamAnalytics8
    'W3_ingest_vitals': ('capture', 22500000, 26),
    'W3_parse_vitals': ('json', 2010000, 2),
    'W3_parse_labs': ('json', 1675000, 3),
    'W3_parse_imaging': ('filter', 6000000, 3),
    'W3_vitals_anomaly': ('conv', 720, 5),
    'W3_lab_risk_score': ('matmul', 1145, 3),
    'W3_deidentify_phi': ('hash', 11384615, 13),
    'W3_stream_aggregate': ('reduce', 1419231, 13),

    # S09 CameraCapturePipeline6
    'S09_capture': ('capture', 18135000, 1),
    'S09_demosaic': ('conv', 360, 1),
    'S09_denoise': ('conv', 518, 1),
    'S09_tone_map': ('filter', 781200, 1),
    'S09_encode': ('hash', 6911600, 1),
    'S09_store': ('copy', 8702000, 1),

    # S10 SplitInference5
    'S10_ingest': ('capture', 8404500, 1),
    'S10_encode': ('conv', 601, 1),
    'S10_cross': ('copy', 8626000, 1),
    'S10_infer': ('matmul', 1150, 1),
    'S10_decode': ('reduce', 840090, 1),

    # S15 CloudGameLoop6
    'S15_input': ('capture', 6942000, 1),
    'S15_render': ('matmul', 1060, 1),
    'S15_encode': ('conv', 617, 1),
    'S15_packetise': ('json', 109545, 1),
    'S15_stream': ('copy', 8056000, 1),
    'S15_ack': ('hash', 440300, 1),

    # S19 BlobAudit5
    'S19_ingest': ('capture', 4660500, 1),
    'S19_digest': ('hash', 3119100, 1),
    'S19_parse': ('json', 779612, 1),
    'S19_filter': ('filter', 399000, 1),
    'S19_seal': ('hash', 338550, 1),

    # S33 ParallelWide8
    'S33_branch_a': ('matmul', 1205, 12),
    'S33_branch_b': ('matmul', 1205, 12),
    'S33_branch_c': ('matmul', 1205, 12),
    'S33_branch_d': ('matmul', 1205, 12),
    'S33_branch_e': ('matmul', 1205, 12),
    'S33_branch_f': ('matmul', 1205, 12),
    'S33_branch_g': ('matmul', 1205, 12),
    'S33_branch_h': ('matmul', 1205, 12),

    # S36 FedAvgRound8
    'S36_client_a': ('matmul', 996, 1),
    'S36_client_b': ('matmul', 997, 1),
    'S36_client_c': ('matmul', 997, 1),
    'S36_client_d': ('matmul', 1005, 1),
    'S36_client_e': ('matmul', 999, 1),
    'S36_client_f': ('matmul', 997, 1),
    'S36_aggregate': ('reduce', 1396597, 3),
    'S36_publish': ('hash', 788100, 1),

    # S41 WearableECG6
    'S41_read': ('capture', 4426500, 1),
    'S41_filter': ('filter', 400000, 1),
    'S41_features': ('reduce', 1121760, 1),
    'S41_classify': ('matmul', 896, 1),
    'S41_summarize': ('json', 55141, 1),
    'S41_alert': ('hash', 493950, 1),

    # S46 UAVSurveyFlight6
    'S46_capture_tile': ('capture', 10569000, 1),
    'S46_geotag': ('json', 162810, 1),
    'S46_stitch': ('conv', 651, 4),
    'S46_orthomosaic': ('filter', 5851600, 1),
    'S46_index': ('json', 262975, 1),
    'S46_publish': ('hash', 771450, 1),

    # S47 SurtracTraffic5
    'S47_sense': ('filter', 5810600, 1),
    'S47_predict': ('matmul', 1033, 1),
    'S47_schedule': ('matmul', 1038, 1),
    'S47_plan': ('json', 654657, 1),
    'S47_dispatch': ('hash', 1357900, 1),

    # A01 AlibabaLive01 (j_17491, fork_join)
    'A01_t1': ('filter', 4340500, 2),
    'A01_t2': ('conv', 651, 2),
    'A01_t3': ('matmul', 1092, 1),
    'A01_t4': ('conv', 652, 2),
    'A01_t5': ('matmul', 1092, 1),
    'A01_t6': ('hash', 11483743, 7),

    # A02 AlibabaLive02 (j_111224, fan_out)
    'A02_t1': ('filter', 6799800, 1),
    'A02_t2': ('copy', 11433292, 113),
    'A02_t3': ('json', 2277933, 1),
    'A02_t4': ('hash', 10483025, 6),
    'A02_t5': ('copy', 11433292, 113),

    # A03 AlibabaLive03 (j_132981, layered_multi_sink)
    'A03_t1': ('capture', 19500000, 6),
    'A03_t2': ('capture', 21424000, 6),
    'A03_t3': ('hash', 7694150, 2),
    'A03_t4': ('hash', 9944675, 2),
    'A03_t5': ('reduce', 1469303, 3),

    # A04 AlibabaLive04 (j_101141, layered_diamond)
    'A04_t1': ('capture', 22098700, 15),
    'A04_t2': ('capture', 22400368, 19),
    'A04_t3': ('hash', 10482717, 3),
    'A04_t4': ('copy', 11442164, 73),
    'A04_t5': ('reduce', 1287459, 7),

    # A05 AlibabaLive05 (j_101564, fan_in)
    'A05_t1': ('capture', 20923500, 9),
    'A05_t2': ('capture', 20923500, 9),
    'A05_t3': ('hash', 8129517, 3),
    'A05_t4': ('copy', 11385318, 44),
    'A05_t5': ('reduce', 1335848, 6),

    # A06 AlibabaLive06 (j_154315, fork_join)
    'A06_t1': ('capture', 19500000, 6),
    'A06_t2': ('json', 402000, 1),
    'A06_t3': ('hash', 11100000, 1),
    'A06_t4': ('copy', 11400000, 20),
    'A06_t5': ('filter', 1200000, 1),
    'A06_t6': ('json', 402000, 1),
    'A06_t7': ('hash', 11100000, 1),
    'A06_t8': ('hash', 9702788, 4),

    # A07 AlibabaLive07 (j_264753, fan_out)
    'A07_t1': ('capture', 20275125, 8),
    'A07_t2': ('json', 557306, 1),
    'A07_t3': ('matmul', 1066, 1),
    'A07_t4': ('hash', 10452500, 7),
    'A07_t5': ('copy', 11472519, 131),
    'A07_t6': ('json', 1324925, 2),
    'A07_t7': ('hash', 10786557, 7),
    'A07_t8': ('copy', 11424571, 133),

    # A08 AlibabaLive08 (j_316088, layered_multi_sink)
    'A08_t1': ('filter', 6914400, 1),
    'A08_t2': ('filter', 6895399, 1),
    'A08_t3': ('capture', 22523475, 20),
    'A08_t4': ('reduce', 1454605, 11),
    'A08_t5': ('reduce', 1446778, 11),
    'A08_t6': ('json', 1317052, 2),
    'A08_t7': ('hash', 10877471, 7),

    # A09 AlibabaLive09 (j_143811, layered_diamond)
    'A09_t1': ('capture', 20275125, 8),
    'A09_t2': ('filter', 4670200, 2),
    'A09_t3': ('filter', 7909999, 1),
    'A09_t4': ('copy', 11288714, 28),
    'A09_t5': ('reduce', 1425186, 16),
    'A09_t6': ('conv', 704, 2),
    'A09_t7': ('matmul', 1070, 1),
    'A09_t8': ('copy', 11347750, 72),
    'A09_t9': ('reduce', 1426004, 17),
    'A09_t10': ('hash', 11108695, 10),

    # A10 AlibabaLive10 (j_107900, fan_in)
    'A10_t1': ('capture', 22054500, 14),
    'A10_t2': ('capture', 22054500, 14),
    'A10_t3': ('capture', 21626800, 15),
    'A10_t4': ('capture', 22054500, 14),
    'A10_t5': ('filter', 3594800, 1),
    'A10_t6': ('json', 1204258, 1),
    'A10_t7': ('reduce', 1302980, 6),

    # A11 AlibabaLive11 (j_187205, fork_join)
    'A11_t1': ('filter', 7089600, 1),
    'A11_t2': ('conv', 545, 2),
    'A11_t3': ('matmul', 1033, 1),
    'A11_t4': ('conv', 543, 2),
    'A11_t5': ('matmul', 1032, 1),
    'A11_t6': ('conv', 558, 2),
    'A11_t7': ('matmul', 1034, 1),
    'A11_t8': ('conv', 568, 2),
    'A11_t9': ('matmul', 1068, 1),
    'A11_t10': ('hash', 11251964, 7),

    # A12 AlibabaLive12 (j_345376, fan_out)
    'A12_t1': ('filter', 6052100, 2),
    'A12_t2': ('copy', 11433292, 113),
    'A12_t3': ('json', 2177299, 1),
    'A12_t4': ('hash', 10019908, 6),
    'A12_t5': ('copy', 11460800, 115),
    'A12_t6': ('json', 2229157, 1),
    'A12_t7': ('hash', 10019908, 6),
    'A12_t8': ('copy', 11433292, 113),
    'A12_t9': ('json', 2177299, 1),

    # A13 AlibabaLive13 (j_129919, layered_multi_sink)
    'A13_t1': ('filter', 7306800, 1),
    'A13_t2': ('filter', 4513400, 2),
    'A13_t3': ('capture', 20275125, 8),
    'A13_t4': ('copy', 11288714, 28),
    'A13_t5': ('filter', 1663600, 1),
    'A13_t6': ('json', 557306, 1),
    'A13_t7': ('reduce', 1419637, 17),
    'A13_t8': ('conv', 588, 3),
    'A13_t9': ('json', 1974892, 2),
    'A13_t10': ('hash', 10906120, 10),
    'A13_t11': ('copy', 11453395, 195),
    'A13_t12': ('json', 1968929, 2),

    # A14 AlibabaLive14 (j_107617, layered_diamond)
    'A14_t1': ('capture', 20923500, 9),
    'A14_t2': ('capture', 20923500, 9),
    'A14_t3': ('capture', 22766250, 10),
    'A14_t4': ('capture', 22903214, 21),
    'A14_t5': ('capture', 22727250, 18),
    'A14_t6': ('capture', 22602938, 16),
    'A14_t7': ('json', 925672, 1),
    'A14_t8': ('reduce', 1489581, 8),
    'A14_t9': ('reduce', 1387081, 8),
    'A14_t10': ('json', 2022261, 1),
    'A14_t11': ('hash', 10155760, 5),
    'A14_t12': ('reduce', 1400560, 9),
    'A14_t13': ('reduce', 1410127, 9),
    'A14_t14': ('copy', 11470466, 103),

    # A15 AlibabaLive15 (j_113628, fan_in)
    'A15_t1': ('capture', 20275125, 8),
    'A15_t2': ('capture', 20275125, 8),
    'A15_t3': ('capture', 22153147, 17),
    'A15_t4': ('capture', 20275125, 8),
    'A15_t5': ('filter', 6155800, 1),
    'A15_t6': ('json', 557306, 1),
    'A15_t7': ('hash', 7694150, 2),
    'A15_t8': ('copy', 11288714, 28),
    'A15_t9': ('reduce', 1439734, 11),

    # A16 AlibabaLive16 (j_118471, layered_diamond)
    'A16_t1': ('filter', 5774600, 1),
    'A16_t2': ('capture', 19500000, 6),
    'A16_t3': ('capture', 20275125, 8),
    'A16_t4': ('capture', 19500000, 6),
    'A16_t5': ('capture', 19500000, 6),
    'A16_t6': ('capture', 21424000, 6),
    'A16_t7': ('hash', 11100000, 1),
    'A16_t8': ('copy', 11288714, 28),
    'A16_t9': ('json', 647019, 1),
    'A16_t10': ('json', 647019, 1),
    'A16_t11': ('json', 720317, 1),
    'A16_t12': ('reduce', 1496756, 8),
    'A16_t13': ('json', 883261, 1),
    'A16_t14': ('json', 883261, 1),
    'A16_t15': ('hash', 10856540, 5),
    'A16_t16': ('hash', 10986410, 5),

    # A17 AlibabaLive17 (j_358571, fan_in)
    'A17_t1': ('capture', 20275125, 8),
    'A17_t2': ('capture', 22766250, 10),
    'A17_t3': ('capture', 20275125, 8),
    'A17_t4': ('capture', 20275125, 8),
    'A17_t5': ('capture', 20275125, 8),
    'A17_t6': ('capture', 20275125, 8),
    'A17_t7': ('hash', 10799375, 2),
    'A17_t8': ('copy', 11385318, 44),
    'A17_t9': ('filter', 2335000, 1),
    'A17_t10': ('json', 782225, 1),
    'A17_t11': ('hash', 9193883, 3),
    'A17_t12': ('copy', 11413217, 46),
    'A17_t13': ('filter', 3327200, 1),
    'A17_t14': ('json', 1031130, 1),
    'A17_t15': ('json', 1138933, 1),
    'A17_t16': ('copy', 11383533, 60),
    'A17_t17': ('json', 1293971, 1),
    'A17_t18': ('json', 1353668, 1),

    # A18 AlibabaLive18 (j_62286, layered_diamond)
    'A18_t1': ('filter', 5063400, 2),
    'A18_t2': ('filter', 6576800, 2),
    'A18_t3': ('matmul', 980, 2),
    'A18_t4': ('conv', 670, 3),
    'A18_t5': ('matmul', 1002, 2),
    'A18_t6': ('conv', 671, 3),
    'A18_t7': ('matmul', 1001, 2),
    'A18_t8': ('conv', 670, 3),
    'A18_t9': ('matmul', 981, 2),
    'A18_t10': ('conv', 671, 3),
    'A18_t11': ('matmul', 1003, 2),
    'A18_t12': ('conv', 673, 3),
    'A18_t13': ('matmul', 1002, 2),
    'A18_t14': ('conv', 672, 3),
    'A18_t15': ('reduce', 1457248, 19),

    # A19 AlibabaLive19 (j_36102, fan_in)
    'A19_t1': ('capture', 20923500, 9),
    'A19_t2': ('capture', 20275125, 8),
    'A19_t3': ('capture', 20275125, 8),
    'A19_t4': ('capture', 20275125, 8),
    'A19_t5': ('capture', 20275125, 8),
    'A19_t6': ('capture', 20923500, 9),
    'A19_t7': ('capture', 20275125, 8),
    'A19_t8': ('capture', 20923500, 9),
    'A19_t9': ('capture', 20275125, 8),
    'A19_t10': ('capture', 20923500, 9),
    'A19_t11': ('hash', 10799375, 2),
    'A19_t12': ('copy', 11375641, 39),
    'A19_t13': ('filter', 2495400, 1),
    'A19_t14': ('json', 782225, 1),
    'A19_t15': ('hash', 7694150, 3),
    'A19_t16': ('copy', 11389708, 48),
    'A19_t17': ('json', 1088616, 1),
    'A19_t18': ('hash', 10694233, 3),

    # A20 AlibabaLive20 (j_203721, layered_diamond)
    'A20_t1': ('capture', 21626800, 15),
    'A20_t2': ('filter', 6155800, 1),
    'A20_t3': ('filter', 5963800, 1),
    'A20_t4': ('capture', 20275125, 8),
    'A20_t5': ('capture', 22066816, 19),
    'A20_t6': ('conv', 654, 3),
    'A20_t7': ('hash', 11033030, 5),
    'A20_t8': ('copy', 11288714, 28),
    'A20_t9': ('filter', 4670200, 1),
    'A20_t10': ('json', 1997873, 1),
    'A20_t11': ('reduce', 1442699, 9),
    'A20_t12': ('copy', 11461162, 105),
    'A20_t13': ('reduce', 1402154, 9),
    'A20_t14': ('reduce', 1488778, 18),
    'A20_t15': ('matmul', 993, 2),
    'A20_t16': ('hash', 10992532, 11),
}

#: live task name -> (work kind, declared_ms, max_outgoing_edge_bytes)
TASK_SPEC_TABLE = {
    # W2 VideoOcrPipeline6
    'W2_video_ingest': ('capture', 40.0, 2000000),
    'W2_frame_decode': ('filter', 180.0, 1500000),
    'W2_object_detect': ('conv', 250.0, 256000),
    'W2_ocr_infer': ('matmul', 220.0, 131072),
    'W2_result_fusion': ('reduce', 65.0, 51200),
    'W2_alert_dispatch': ('json', 45.0, 0),

    # W3 MedicalStreamAnalytics8
    'W3_ingest_vitals': ('capture', 30.0, 1048576),
    'W3_parse_vitals': ('json', 60.0, 204800),
    'W3_parse_labs': ('json', 75.0, 51200),
    'W3_parse_imaging': ('filter', 90.0, 2097152),
    'W3_vitals_anomaly': ('conv', 120.0, 12288),
    'W3_lab_risk_score': ('matmul', 150.0, 20480),
    'W3_deidentify_phi': ('hash', 80.0, 26624),
    'W3_stream_aggregate': ('reduce', 45.0, 0),

    # S09 CameraCapturePipeline6
    'S09_capture': ('capture', 0.93, 12000000),
    'S09_demosaic': ('conv', 12.023, 12000000),
    'S09_denoise': ('conv', 17.289, 12000000),
    'S09_tone_map': ('filter', 3.906, 6000000),
    'S09_encode': ('hash', 3.736, 2000000),
    'S09_store': ('copy', 0.229, 0),

    # S10 SplitInference5
    'S10_ingest': ('capture', 0.431, 802816),
    'S10_encode': ('conv', 20.064, 802816),
    'S10_cross': ('copy', 0.227, 802816),
    'S10_infer': ('matmul', 50.758, 4096),
    'S10_decode': ('reduce', 2.049, 0),

    # S15 CloudGameLoop6
    'S15_input': ('capture', 0.356, 65536),
    'S15_render': ('matmul', 39.722, 8000000),
    'S15_encode': ('conv', 20.594, 2000000),
    'S15_packetise': ('json', 1.635, 1500000),
    'S15_stream': ('copy', 0.212, 1500000),
    'S15_ack': ('hash', 0.238, 0),

    # S19 BlobAudit5
    'S19_ingest': ('capture', 0.239, 5242880),
    'S19_digest': ('hash', 1.686, 5242880),
    'S19_parse': ('json', 11.636, 2097152),
    'S19_filter': ('filter', 1.995, 209715),
    'S19_seal': ('hash', 0.183, 0),

    # S33 ParallelWide8
    'S33_branch_a': ('matmul', 700.0, 0),
    'S33_branch_b': ('matmul', 700.0, 0),
    'S33_branch_c': ('matmul', 700.0, 0),
    'S33_branch_d': ('matmul', 700.0, 0),
    'S33_branch_e': ('matmul', 700.0, 0),
    'S33_branch_f': ('matmul', 700.0, 0),
    'S33_branch_g': ('matmul', 700.0, 0),
    'S33_branch_h': ('matmul', 700.0, 0),

    # S36 FedAvgRound8
    'S36_client_a': ('matmul', 32.947, 4194304),
    'S36_client_b': ('matmul', 33.019, 4194304),
    'S36_client_c': ('matmul', 33.005, 4194304),
    'S36_client_d': ('matmul', 33.845, 4194304),
    'S36_client_e': ('matmul', 33.246, 4194304),
    'S36_client_f': ('matmul', 33.018, 4194304),
    'S36_aggregate': ('reduce', 10.219, 4096),
    'S36_publish': ('hash', 0.426, 0),

    # S41 WearableECG6
    'S41_read': ('capture', 0.227, 40960),
    'S41_filter': ('filter', 2.0, 40960),
    'S41_features': ('reduce', 2.736, 8192),
    'S41_classify': ('matmul', 24.007, 1024),
    'S41_summarize': ('json', 0.823, 512),
    'S41_alert': ('hash', 0.267, 0),

    # S46 UAVSurveyFlight6
    'S46_capture_tile': ('capture', 0.542, 6000000),
    'S46_geotag': ('json', 2.43, 6000000),
    'S46_stitch': ('conv', 86.772, 6000000),
    'S46_orthomosaic': ('filter', 29.258, 4000000),
    'S46_index': ('json', 3.925, 262144),
    'S46_publish': ('hash', 0.417, 0),

    # S47 SurtracTraffic5
    'S47_sense': ('filter', 29.053, 32768),
    'S47_predict': ('matmul', 36.765, 8192),
    'S47_schedule': ('matmul', 37.332, 4096),
    'S47_plan': ('json', 9.771, 1024),
    'S47_dispatch': ('hash', 0.734, 0),

    # A01 AlibabaLive01
    'A01_t1': ('filter', 43.405, 19333),
    'A01_t2': ('conv', 43.422, 6554),
    'A01_t3': ('matmul', 43.422, 6554),
    'A01_t4': ('conv', 43.435, 6554),
    'A01_t5': ('matmul', 43.435, 6554),
    'A01_t6': ('hash', 43.452, 0),

    # A02 AlibabaLive02
    'A02_t1': ('filter', 33.999, 9830),
    'A02_t2': ('copy', 33.999, 0),
    'A02_t3': ('json', 33.999, 0),
    'A02_t4': ('hash', 33.999, 0),
    'A02_t5': ('copy', 33.999, 0),

    # A03 AlibabaLive03
    'A03_t1': ('capture', 6.0, 6554),
    'A03_t2': ('capture', 6.592, 6554),
    'A03_t3': ('hash', 8.318, 6554),
    'A03_t4': ('hash', 10.751, 0),
    'A03_t5': ('reduce', 10.751, 0),

    # A04 AlibabaLive04
    'A04_t1': ('capture', 16.999, 9830),
    'A04_t2': ('capture', 21.826, 12780),
    'A04_t3': ('hash', 16.999, 6554),
    'A04_t4': ('copy', 21.981, 6554),
    'A04_t5': ('reduce', 21.981, 0),

    # A05 AlibabaLive05
    'A05_t1': ('capture', 9.657, 6554),
    'A05_t2': ('capture', 9.657, 6554),
    'A05_t3': ('hash', 13.183, 6554),
    'A05_t4': ('copy', 13.183, 6554),
    'A05_t5': ('reduce', 19.549, 0),

    # A06 AlibabaLive06
    'A06_t1': ('capture', 6.0, 6554),
    'A06_t2': ('json', 6.0, 6554),
    'A06_t3': ('hash', 6.0, 6554),
    'A06_t4': ('copy', 6.0, 6554),
    'A06_t5': ('filter', 6.0, 6554),
    'A06_t6': ('json', 6.0, 6554),
    'A06_t7': ('hash', 6.0, 6554),
    'A06_t8': ('hash', 20.979, 0),

    # A07 AlibabaLive07
    'A07_t1': ('capture', 8.318, 9830),
    'A07_t2': ('json', 8.318, 12780),
    'A07_t3': ('matmul', 40.408, 9830),
    'A07_t4': ('hash', 39.55, 0),
    'A07_t5': ('copy', 39.55, 0),
    'A07_t6': ('json', 39.55, 0),
    'A07_t7': ('hash', 40.814, 0),
    'A07_t8': ('copy', 39.986, 0),

    # A08 AlibabaLive08
    'A08_t1': ('filter', 34.572, 6554),
    'A08_t2': ('filter', 34.477, 6554),
    'A08_t3': ('capture', 23.101, 19333),
    'A08_t4': ('reduce', 39.026, 16056),
    'A08_t5': ('reduce', 38.816, 6554),
    'A08_t6': ('json', 39.315, 0),
    'A08_t7': ('hash', 41.158, 0),

    # A09 AlibabaLive09
    'A09_t1': ('capture', 8.318, 9830),
    'A09_t2': ('filter', 46.702, 9830),
    'A09_t3': ('filter', 39.55, 9830),
    'A09_t4': ('copy', 8.318, 12780),
    'A09_t5': ('reduce', 55.617, 19333),
    'A09_t6': ('conv', 46.944, 9830),
    'A09_t7': ('matmul', 40.814, 9830),
    'A09_t8': ('copy', 21.501, 9830),
    'A09_t9': ('reduce', 59.127, 19333),
    'A09_t10': ('hash', 60.047, 0),

    # A10 AlibabaLive10
    'A10_t1': ('capture', 15.834, 6554),
    'A10_t2': ('capture', 15.834, 6554),
    'A10_t3': ('capture', 16.636, 6554),
    'A10_t4': ('capture', 15.834, 6554),
    'A10_t5': ('filter', 17.974, 6554),
    'A10_t6': ('json', 17.974, 6554),
    'A10_t7': ('reduce', 19.068, 0),

    # A11 AlibabaLive11
    'A11_t1': ('filter', 35.448, 16056),
    'A11_t2': ('conv', 36.341, 12780),
    'A11_t3': ('matmul', 36.735, 16056),
    'A11_t4': ('conv', 36.199, 16056),
    'A11_t5': ('matmul', 36.588, 16056),
    'A11_t6': ('conv', 37.179, 16056),
    'A11_t7': ('matmul', 36.891, 16056),
    'A11_t8': ('conv', 37.892, 16056),
    'A11_t9': ('matmul', 40.659, 16056),
    'A11_t10': ('hash', 42.575, 0),

    # A12 AlibabaLive12
    'A12_t1': ('filter', 60.521, 16056),
    'A12_t2': ('copy', 33.999, 0),
    'A12_t3': ('json', 32.497, 0),
    'A12_t4': ('hash', 32.497, 0),
    'A12_t5': ('copy', 34.684, 0),
    'A12_t6': ('json', 33.271, 0),
    'A12_t7': ('hash', 32.497, 0),
    'A12_t8': ('copy', 33.999, 0),
    'A12_t9': ('json', 32.497, 0),

    # A13 AlibabaLive13
    'A13_t1': ('filter', 36.534, 16056),
    'A13_t2': ('filter', 45.134, 9830),
    'A13_t3': ('capture', 8.318, 9830),
    'A13_t4': ('copy', 8.318, 12780),
    'A13_t5': ('filter', 8.318, 12780),
    'A13_t6': ('json', 8.318, 12780),
    'A13_t7': ('reduce', 58.863, 25887),
    'A13_t8': ('conv', 58.774, 16056),
    'A13_t9': ('json', 58.952, 0),
    'A13_t10': ('hash', 58.952, 0),
    'A13_t11': ('copy', 58.774, 0),
    'A13_t12': ('json', 58.774, 0),

    # A14 AlibabaLive14
    'A14_t1': ('capture', 9.657, 6554),
    'A14_t2': ('capture', 9.657, 6554),
    'A14_t3': ('capture', 11.675, 6554),
    'A14_t4': ('capture', 24.665, 16056),
    'A14_t5': ('capture', 20.979, 12780),
    'A14_t6': ('capture', 18.546, 12780),
    'A14_t7': ('json', 13.816, 6554),
    'A14_t8': ('reduce', 29.065, 12780),
    'A14_t9': ('reduce', 27.065, 12780),
    'A14_t10': ('json', 30.183, 12780),
    'A14_t11': ('hash', 27.448, 6554),
    'A14_t12': ('reduce', 30.744, 12780),
    'A14_t13': ('reduce', 30.954, 6554),
    'A14_t14': ('copy', 31.091, 0),

    # A15 AlibabaLive15
    'A15_t1': ('capture', 8.318, 9830),
    'A15_t2': ('capture', 8.318, 9830),
    'A15_t3': ('capture', 19.313, 9830),
    'A15_t4': ('capture', 8.318, 9830),
    'A15_t5': ('filter', 30.779, 9830),
    'A15_t6': ('json', 8.318, 12780),
    'A15_t7': ('hash', 8.318, 12780),
    'A15_t8': ('copy', 8.318, 16056),
    'A15_t9': ('reduce', 38.627, 0),

    # A16 AlibabaLive16
    'A16_t1': ('filter', 28.873, 12780),
    'A16_t2': ('capture', 6.0, 9830),
    'A16_t3': ('capture', 8.318, 9830),
    'A16_t4': ('capture', 6.0, 6554),
    'A16_t5': ('capture', 6.0, 6554),
    'A16_t6': ('capture', 6.592, 9830),
    'A16_t7': ('hash', 6.0, 6554),
    'A16_t8': ('copy', 8.318, 6554),
    'A16_t9': ('json', 9.657, 6554),
    'A16_t10': ('json', 9.657, 6554),
    'A16_t11': ('json', 10.751, 6554),
    'A16_t12': ('reduce', 29.205, 6554),
    'A16_t13': ('json', 13.183, 6554),
    'A16_t14': ('json', 13.183, 9830),
    'A16_t15': ('hash', 29.342, 6554),
    'A16_t16': ('hash', 29.693, 0),

    # A17 AlibabaLive17
    'A17_t1': ('capture', 8.318, 6554),
    'A17_t2': ('capture', 11.675, 6554),
    'A17_t3': ('capture', 8.318, 6554),
    'A17_t4': ('capture', 8.318, 6554),
    'A17_t5': ('capture', 8.318, 6554),
    'A17_t6': ('capture', 8.318, 6554),
    'A17_t7': ('hash', 11.675, 6554),
    'A17_t8': ('copy', 13.183, 6554),
    'A17_t9': ('filter', 11.675, 6554),
    'A17_t10': ('json', 11.675, 6554),
    'A17_t11': ('hash', 14.909, 6554),
    'A17_t12': ('copy', 13.816, 6554),
    'A17_t13': ('filter', 16.636, 6554),
    'A17_t14': ('json', 15.39, 6554),
    'A17_t15': ('json', 16.999, 6554),
    'A17_t16': ('copy', 17.974, 6554),
    'A17_t17': ('json', 19.313, 6554),
    'A17_t18': ('json', 20.204, 0),

    # A18 AlibabaLive18
    'A18_t1': ('filter', 50.634, 9830),
    'A18_t2': ('filter', 65.768, 9830),
    'A18_t3': ('matmul', 62.709, 16056),
    'A18_t4': ('conv', 67.002, 16056),
    'A18_t5': ('matmul', 67.047, 16056),
    'A18_t6': ('conv', 67.137, 16056),
    'A18_t7': ('matmul', 66.911, 16056),
    'A18_t8': ('conv', 66.957, 16056),
    'A18_t9': ('matmul', 63.027, 16056),
    'A18_t10': ('conv', 67.137, 16056),
    'A18_t11': ('matmul', 67.27, 16056),
    'A18_t12': ('conv', 67.314, 16056),
    'A18_t13': ('matmul', 67.092, 16056),
    'A18_t14': ('conv', 67.181, 16056),
    'A18_t15': ('reduce', 67.531, 0),

    # A19 AlibabaLive19
    'A19_t1': ('capture', 9.657, 6554),
    'A19_t2': ('capture', 8.318, 6554),
    'A19_t3': ('capture', 8.318, 6554),
    'A19_t4': ('capture', 8.318, 6554),
    'A19_t5': ('capture', 8.318, 6554),
    'A19_t6': ('capture', 9.657, 6554),
    'A19_t7': ('capture', 8.318, 6554),
    'A19_t8': ('capture', 9.657, 6554),
    'A19_t9': ('capture', 8.318, 6554),
    'A19_t10': ('capture', 9.657, 6554),
    'A19_t11': ('hash', 11.675, 6554),
    'A19_t12': ('copy', 11.675, 6554),
    'A19_t13': ('filter', 12.477, 6554),
    'A19_t14': ('json', 11.675, 6554),
    'A19_t15': ('hash', 12.477, 6554),
    'A19_t16': ('copy', 14.387, 6554),
    'A19_t17': ('json', 16.248, 6554),
    'A19_t18': ('hash', 17.342, 0),

    # A20 AlibabaLive20
    'A20_t1': ('capture', 16.636, 9830),
    'A20_t2': ('filter', 30.779, 9830),
    'A20_t3': ('filter', 29.819, 11469),
    'A20_t4': ('capture', 8.318, 9830),
    'A20_t5': ('capture', 21.501, 9830),
    'A20_t6': ('conv', 65.361, 17695),
    'A20_t7': ('hash', 29.819, 16056),
    'A20_t8': ('copy', 8.318, 12780),
    'A20_t9': ('filter', 23.351, 16056),
    'A20_t10': ('json', 29.819, 12780),
    'A20_t11': ('reduce', 31.669, 19333),
    'A20_t12': ('copy', 31.669, 16056),
    'A20_t13': ('reduce', 30.779, 20972),
    'A20_t14': ('reduce', 65.361, 19333),
    'A20_t15': ('matmul', 65.361, 16056),
    'A20_t16': ('hash', 65.361, 0),
}

#: application name -> (live task names in topological wave order, workload id)
APP_TABLE = {
    'VideoOcrPipeline6': (['W2_video_ingest', 'W2_frame_decode', 'W2_object_detect', 'W2_ocr_infer', 'W2_result_fusion', 'W2_alert_dispatch'], 'W2'),
    'MedicalStreamAnalytics8': (['W3_ingest_vitals', 'W3_parse_vitals', 'W3_parse_labs', 'W3_parse_imaging', 'W3_vitals_anomaly', 'W3_lab_risk_score', 'W3_deidentify_phi', 'W3_stream_aggregate'], 'W3'),
    'CameraCapturePipeline6': (['S09_capture', 'S09_demosaic', 'S09_denoise', 'S09_tone_map', 'S09_encode', 'S09_store'], 'S09'),
    'SplitInference5': (['S10_ingest', 'S10_encode', 'S10_cross', 'S10_infer', 'S10_decode'], 'S10'),
    'CloudGameLoop6': (['S15_input', 'S15_render', 'S15_encode', 'S15_packetise', 'S15_stream', 'S15_ack'], 'S15'),
    'BlobAudit5': (['S19_ingest', 'S19_digest', 'S19_parse', 'S19_filter', 'S19_seal'], 'S19'),
    'ParallelWide8': (['S33_branch_a', 'S33_branch_b', 'S33_branch_c', 'S33_branch_d', 'S33_branch_e', 'S33_branch_f', 'S33_branch_g', 'S33_branch_h'], 'S33'),
    'FedAvgRound8': (['S36_client_a', 'S36_client_b', 'S36_client_c', 'S36_client_d', 'S36_client_e', 'S36_client_f', 'S36_aggregate', 'S36_publish'], 'S36'),
    'WearableECG6': (['S41_read', 'S41_filter', 'S41_features', 'S41_classify', 'S41_summarize', 'S41_alert'], 'S41'),
    'UAVSurveyFlight6': (['S46_capture_tile', 'S46_geotag', 'S46_stitch', 'S46_orthomosaic', 'S46_index', 'S46_publish'], 'S46'),
    'SurtracTraffic5': (['S47_sense', 'S47_predict', 'S47_schedule', 'S47_plan', 'S47_dispatch'], 'S47'),
    'AlibabaLive01': (['A01_t1', 'A01_t2', 'A01_t3', 'A01_t4', 'A01_t5', 'A01_t6'], 'A01'),
    'AlibabaLive02': (['A02_t1', 'A02_t2', 'A02_t3', 'A02_t4', 'A02_t5'], 'A02'),
    'AlibabaLive03': (['A03_t1', 'A03_t2', 'A03_t3', 'A03_t4', 'A03_t5'], 'A03'),
    'AlibabaLive04': (['A04_t1', 'A04_t2', 'A04_t3', 'A04_t4', 'A04_t5'], 'A04'),
    'AlibabaLive05': (['A05_t1', 'A05_t2', 'A05_t3', 'A05_t4', 'A05_t5'], 'A05'),
    'AlibabaLive06': (['A06_t1', 'A06_t2', 'A06_t3', 'A06_t4', 'A06_t5', 'A06_t6', 'A06_t7', 'A06_t8'], 'A06'),
    'AlibabaLive07': (['A07_t1', 'A07_t2', 'A07_t3', 'A07_t4', 'A07_t5', 'A07_t6', 'A07_t7', 'A07_t8'], 'A07'),
    'AlibabaLive08': (['A08_t1', 'A08_t2', 'A08_t3', 'A08_t4', 'A08_t5', 'A08_t6', 'A08_t7'], 'A08'),
    'AlibabaLive09': (['A09_t1', 'A09_t2', 'A09_t3', 'A09_t4', 'A09_t5', 'A09_t6', 'A09_t7', 'A09_t8', 'A09_t9', 'A09_t10'], 'A09'),
    'AlibabaLive10': (['A10_t1', 'A10_t2', 'A10_t3', 'A10_t4', 'A10_t5', 'A10_t6', 'A10_t7'], 'A10'),
    'AlibabaLive11': (['A11_t1', 'A11_t2', 'A11_t3', 'A11_t4', 'A11_t5', 'A11_t6', 'A11_t7', 'A11_t8', 'A11_t9', 'A11_t10'], 'A11'),
    'AlibabaLive12': (['A12_t1', 'A12_t2', 'A12_t3', 'A12_t4', 'A12_t5', 'A12_t6', 'A12_t7', 'A12_t8', 'A12_t9'], 'A12'),
    'AlibabaLive13': (['A13_t1', 'A13_t2', 'A13_t3', 'A13_t4', 'A13_t5', 'A13_t6', 'A13_t7', 'A13_t8', 'A13_t9', 'A13_t10', 'A13_t11', 'A13_t12'], 'A13'),
    'AlibabaLive14': (['A14_t1', 'A14_t2', 'A14_t3', 'A14_t4', 'A14_t5', 'A14_t6', 'A14_t7', 'A14_t8', 'A14_t9', 'A14_t10', 'A14_t11', 'A14_t12', 'A14_t13', 'A14_t14'], 'A14'),
    'AlibabaLive15': (['A15_t1', 'A15_t2', 'A15_t3', 'A15_t4', 'A15_t5', 'A15_t6', 'A15_t7', 'A15_t8', 'A15_t9'], 'A15'),
    'AlibabaLive16': (['A16_t1', 'A16_t2', 'A16_t3', 'A16_t4', 'A16_t5', 'A16_t6', 'A16_t7', 'A16_t8', 'A16_t9', 'A16_t10', 'A16_t11', 'A16_t12', 'A16_t13', 'A16_t14', 'A16_t15', 'A16_t16'], 'A16'),
    'AlibabaLive17': (['A17_t1', 'A17_t2', 'A17_t3', 'A17_t4', 'A17_t5', 'A17_t6', 'A17_t7', 'A17_t8', 'A17_t9', 'A17_t10', 'A17_t11', 'A17_t12', 'A17_t13', 'A17_t14', 'A17_t15', 'A17_t16', 'A17_t17', 'A17_t18'], 'A17'),
    'AlibabaLive18': (['A18_t1', 'A18_t2', 'A18_t3', 'A18_t4', 'A18_t5', 'A18_t6', 'A18_t7', 'A18_t8', 'A18_t9', 'A18_t10', 'A18_t11', 'A18_t12', 'A18_t13', 'A18_t14', 'A18_t15'], 'A18'),
    'AlibabaLive19': (['A19_t1', 'A19_t2', 'A19_t3', 'A19_t4', 'A19_t5', 'A19_t6', 'A19_t7', 'A19_t8', 'A19_t9', 'A19_t10', 'A19_t11', 'A19_t12', 'A19_t13', 'A19_t14', 'A19_t15', 'A19_t16', 'A19_t17', 'A19_t18'], 'A19'),
    'AlibabaLive20': (['A20_t1', 'A20_t2', 'A20_t3', 'A20_t4', 'A20_t5', 'A20_t6', 'A20_t7', 'A20_t8', 'A20_t9', 'A20_t10', 'A20_t11', 'A20_t12', 'A20_t13', 'A20_t14', 'A20_t15', 'A20_t16'], 'A20'),
}

#: multi-branch application name -> topological level waves tuple[tuple[str, ...], ...]
APP_WAVES_TABLE = {
    'VideoOcrPipeline6': (('W2_video_ingest',), ('W2_frame_decode',), ('W2_object_detect', 'W2_ocr_infer'), ('W2_result_fusion',), ('W2_alert_dispatch',)),
    'MedicalStreamAnalytics8': (('W3_ingest_vitals',), ('W3_parse_vitals', 'W3_parse_labs', 'W3_parse_imaging'), ('W3_vitals_anomaly', 'W3_lab_risk_score', 'W3_deidentify_phi'), ('W3_stream_aggregate',)),
    'ParallelWide8': (('S33_branch_a', 'S33_branch_b', 'S33_branch_c', 'S33_branch_d', 'S33_branch_e', 'S33_branch_f', 'S33_branch_g', 'S33_branch_h'),),
    'FedAvgRound8': (('S36_client_a', 'S36_client_b', 'S36_client_c', 'S36_client_d', 'S36_client_e', 'S36_client_f'), ('S36_aggregate',), ('S36_publish',)),
    'AlibabaLive01': (('A01_t1',), ('A01_t2', 'A01_t3'), ('A01_t4', 'A01_t5'), ('A01_t6',)),
    'AlibabaLive02': (('A02_t1',), ('A02_t2', 'A02_t3', 'A02_t4', 'A02_t5')),
    'AlibabaLive03': (('A03_t1', 'A03_t2'), ('A03_t3',), ('A03_t4', 'A03_t5')),
    'AlibabaLive04': (('A04_t1', 'A04_t2'), ('A04_t3', 'A04_t4'), ('A04_t5',)),
    'AlibabaLive05': (('A05_t1', 'A05_t2'), ('A05_t3', 'A05_t4'), ('A05_t5',)),
    'AlibabaLive06': (('A06_t1',), ('A06_t2', 'A06_t3', 'A06_t4'), ('A06_t5', 'A06_t6', 'A06_t7'), ('A06_t8',)),
    'AlibabaLive07': (('A07_t1',), ('A07_t2',), ('A07_t3',), ('A07_t4', 'A07_t5', 'A07_t6', 'A07_t7', 'A07_t8')),
    'AlibabaLive08': (('A08_t1', 'A08_t2', 'A08_t3'), ('A08_t4', 'A08_t5'), ('A08_t6', 'A08_t7')),
    'AlibabaLive09': (('A09_t1', 'A09_t2', 'A09_t3'), ('A09_t4', 'A09_t5'), ('A09_t6', 'A09_t7', 'A09_t8'), ('A09_t9',), ('A09_t10',)),
    'AlibabaLive10': (('A10_t1', 'A10_t2', 'A10_t3', 'A10_t4'), ('A10_t5', 'A10_t6'), ('A10_t7',)),
    'AlibabaLive11': (('A11_t1',), ('A11_t2', 'A11_t3', 'A11_t4', 'A11_t5', 'A11_t6', 'A11_t7', 'A11_t8', 'A11_t9'), ('A11_t10',)),
    'AlibabaLive12': (('A12_t1',), ('A12_t2', 'A12_t3', 'A12_t4', 'A12_t5', 'A12_t6', 'A12_t7', 'A12_t8', 'A12_t9')),
    'AlibabaLive13': (('A13_t1', 'A13_t2', 'A13_t3'), ('A13_t4', 'A13_t5', 'A13_t6'), ('A13_t7',), ('A13_t8', 'A13_t9', 'A13_t10', 'A13_t11'), ('A13_t12',)),
    'AlibabaLive14': (('A14_t1', 'A14_t2', 'A14_t3', 'A14_t4', 'A14_t5', 'A14_t6'), ('A14_t7', 'A14_t8'), ('A14_t9', 'A14_t10'), ('A14_t11', 'A14_t12'), ('A14_t13',), ('A14_t14',)),
    'AlibabaLive15': (('A15_t1', 'A15_t2', 'A15_t3', 'A15_t4', 'A15_t5'), ('A15_t6', 'A15_t7', 'A15_t8'), ('A15_t9',)),
    'AlibabaLive16': (('A16_t1', 'A16_t2', 'A16_t3', 'A16_t4', 'A16_t5', 'A16_t6'), ('A16_t7',), ('A16_t8',), ('A16_t9', 'A16_t10', 'A16_t11'), ('A16_t12', 'A16_t13', 'A16_t14'), ('A16_t15',), ('A16_t16',)),
    'AlibabaLive17': (('A17_t1', 'A17_t2', 'A17_t3', 'A17_t4', 'A17_t5', 'A17_t6'), ('A17_t7', 'A17_t8', 'A17_t9', 'A17_t10'), ('A17_t11', 'A17_t12'), ('A17_t13', 'A17_t14'), ('A17_t15',), ('A17_t16',), ('A17_t17',), ('A17_t18',)),
    'AlibabaLive18': (('A18_t1', 'A18_t2'), ('A18_t3', 'A18_t4', 'A18_t5', 'A18_t6', 'A18_t7', 'A18_t8'), ('A18_t9', 'A18_t10', 'A18_t11', 'A18_t12', 'A18_t13', 'A18_t14'), ('A18_t15',)),
    'AlibabaLive19': (('A19_t1', 'A19_t2', 'A19_t3', 'A19_t4', 'A19_t5', 'A19_t6', 'A19_t7', 'A19_t8', 'A19_t9', 'A19_t10'), ('A19_t11', 'A19_t12', 'A19_t13', 'A19_t14', 'A19_t15'), ('A19_t16',), ('A19_t17',), ('A19_t18',)),
    'AlibabaLive20': (('A20_t1', 'A20_t2', 'A20_t3', 'A20_t4', 'A20_t5'), ('A20_t6', 'A20_t7', 'A20_t8', 'A20_t9'), ('A20_t10', 'A20_t11'), ('A20_t12', 'A20_t13'), ('A20_t14',), ('A20_t15',), ('A20_t16',)),
}

#: application name -> directed edges tuple[(src_task, dst_task, bytes_uv), ...]
APP_EDGES_TABLE = {
    'VideoOcrPipeline6': (('W2_video_ingest', 'W2_frame_decode', 2000000), ('W2_frame_decode', 'W2_object_detect', 1500000), ('W2_frame_decode', 'W2_ocr_infer', 800000), ('W2_object_detect', 'W2_result_fusion', 256000), ('W2_ocr_infer', 'W2_result_fusion', 131072), ('W2_result_fusion', 'W2_alert_dispatch', 51200)),
    'MedicalStreamAnalytics8': (('W3_ingest_vitals', 'W3_parse_vitals', 25600), ('W3_ingest_vitals', 'W3_parse_labs', 40960), ('W3_ingest_vitals', 'W3_parse_imaging', 1048576), ('W3_parse_vitals', 'W3_vitals_anomaly', 204800), ('W3_parse_labs', 'W3_lab_risk_score', 51200), ('W3_parse_imaging', 'W3_deidentify_phi', 2097152), ('W3_vitals_anomaly', 'W3_stream_aggregate', 12288), ('W3_lab_risk_score', 'W3_stream_aggregate', 20480), ('W3_deidentify_phi', 'W3_stream_aggregate', 26624)),
    'CameraCapturePipeline6': (('S09_capture', 'S09_demosaic', 12000000), ('S09_demosaic', 'S09_denoise', 12000000), ('S09_denoise', 'S09_tone_map', 12000000), ('S09_tone_map', 'S09_encode', 6000000), ('S09_encode', 'S09_store', 2000000)),
    'SplitInference5': (('S10_ingest', 'S10_encode', 802816), ('S10_encode', 'S10_cross', 802816), ('S10_cross', 'S10_infer', 802816), ('S10_infer', 'S10_decode', 4096)),
    'CloudGameLoop6': (('S15_input', 'S15_render', 65536), ('S15_render', 'S15_encode', 8000000), ('S15_encode', 'S15_packetise', 2000000), ('S15_packetise', 'S15_stream', 1500000), ('S15_stream', 'S15_ack', 1500000)),
    'BlobAudit5': (('S19_ingest', 'S19_digest', 5242880), ('S19_digest', 'S19_parse', 5242880), ('S19_parse', 'S19_filter', 2097152), ('S19_filter', 'S19_seal', 209715)),
    'ParallelWide8': (),
    'FedAvgRound8': (('S36_client_a', 'S36_aggregate', 4194304), ('S36_client_b', 'S36_aggregate', 4194304), ('S36_client_c', 'S36_aggregate', 4194304), ('S36_client_d', 'S36_aggregate', 4194304), ('S36_client_e', 'S36_aggregate', 4194304), ('S36_client_f', 'S36_aggregate', 4194304), ('S36_aggregate', 'S36_publish', 4096)),
    'WearableECG6': (('S41_read', 'S41_filter', 40960), ('S41_filter', 'S41_features', 40960), ('S41_features', 'S41_classify', 8192), ('S41_classify', 'S41_summarize', 1024), ('S41_summarize', 'S41_alert', 512)),
    'UAVSurveyFlight6': (('S46_capture_tile', 'S46_geotag', 6000000), ('S46_geotag', 'S46_stitch', 6000000), ('S46_stitch', 'S46_orthomosaic', 6000000), ('S46_orthomosaic', 'S46_index', 4000000), ('S46_index', 'S46_publish', 262144)),
    'SurtracTraffic5': (('S47_sense', 'S47_predict', 32768), ('S47_predict', 'S47_schedule', 8192), ('S47_schedule', 'S47_plan', 4096), ('S47_plan', 'S47_dispatch', 1024)),
    'AlibabaLive01': (('A01_t1', 'A01_t2', 19333), ('A01_t1', 'A01_t3', 19333), ('A01_t2', 'A01_t4', 6554), ('A01_t3', 'A01_t5', 6554), ('A01_t4', 'A01_t6', 6554), ('A01_t5', 'A01_t6', 6554)),
    'AlibabaLive02': (('A02_t1', 'A02_t2', 9830), ('A02_t1', 'A02_t3', 9830), ('A02_t1', 'A02_t4', 9830), ('A02_t1', 'A02_t5', 9830)),
    'AlibabaLive03': (('A03_t1', 'A03_t3', 6554), ('A03_t2', 'A03_t5', 6554), ('A03_t3', 'A03_t4', 6554), ('A03_t3', 'A03_t5', 6554)),
    'AlibabaLive04': (('A04_t1', 'A04_t3', 9830), ('A04_t2', 'A04_t4', 12780), ('A04_t2', 'A04_t5', 12780), ('A04_t3', 'A04_t5', 6554), ('A04_t4', 'A04_t5', 6554)),
    'AlibabaLive05': (('A05_t1', 'A05_t3', 6554), ('A05_t2', 'A05_t4', 6554), ('A05_t3', 'A05_t5', 6554), ('A05_t4', 'A05_t5', 6554)),
    'AlibabaLive06': (('A06_t1', 'A06_t2', 6554), ('A06_t1', 'A06_t3', 6554), ('A06_t1', 'A06_t4', 6554), ('A06_t2', 'A06_t5', 6554), ('A06_t3', 'A06_t6', 6554), ('A06_t4', 'A06_t7', 6554), ('A06_t5', 'A06_t8', 6554), ('A06_t6', 'A06_t8', 6554), ('A06_t7', 'A06_t8', 6554)),
    'AlibabaLive07': (('A07_t1', 'A07_t2', 9830), ('A07_t2', 'A07_t3', 12780), ('A07_t3', 'A07_t4', 9830), ('A07_t3', 'A07_t5', 9830), ('A07_t3', 'A07_t6', 9830), ('A07_t3', 'A07_t7', 9830), ('A07_t3', 'A07_t8', 9830)),
    'AlibabaLive08': (('A08_t1', 'A08_t4', 6554), ('A08_t1', 'A08_t5', 6554), ('A08_t2', 'A08_t4', 6554), ('A08_t2', 'A08_t5', 6554), ('A08_t3', 'A08_t4', 19333), ('A08_t4', 'A08_t6', 16056), ('A08_t5', 'A08_t7', 6554)),
    'AlibabaLive09': (('A09_t1', 'A09_t4', 9830), ('A09_t2', 'A09_t5', 9830), ('A09_t3', 'A09_t5', 9830), ('A09_t4', 'A09_t6', 12780), ('A09_t4', 'A09_t7', 12780), ('A09_t4', 'A09_t8', 12780), ('A09_t5', 'A09_t9', 19333), ('A09_t6', 'A09_t9', 9830), ('A09_t7', 'A09_t9', 9830), ('A09_t8', 'A09_t9', 9830), ('A09_t9', 'A09_t10', 19333)),
    'AlibabaLive10': (('A10_t1', 'A10_t5', 6554), ('A10_t2', 'A10_t6', 6554), ('A10_t3', 'A10_t7', 6554), ('A10_t4', 'A10_t7', 6554), ('A10_t5', 'A10_t7', 6554), ('A10_t6', 'A10_t7', 6554)),
    'AlibabaLive11': (('A11_t1', 'A11_t2', 16056), ('A11_t1', 'A11_t3', 16056), ('A11_t1', 'A11_t4', 16056), ('A11_t1', 'A11_t5', 16056), ('A11_t1', 'A11_t6', 16056), ('A11_t1', 'A11_t7', 16056), ('A11_t1', 'A11_t8', 16056), ('A11_t1', 'A11_t9', 16056), ('A11_t1', 'A11_t10', 16056), ('A11_t2', 'A11_t10', 12780), ('A11_t3', 'A11_t10', 16056), ('A11_t4', 'A11_t10', 16056), ('A11_t5', 'A11_t10', 16056), ('A11_t6', 'A11_t10', 16056), ('A11_t7', 'A11_t10', 16056), ('A11_t8', 'A11_t10', 16056), ('A11_t9', 'A11_t10', 16056)),
    'AlibabaLive12': (('A12_t1', 'A12_t2', 16056), ('A12_t1', 'A12_t3', 16056), ('A12_t1', 'A12_t4', 16056), ('A12_t1', 'A12_t5', 16056), ('A12_t1', 'A12_t6', 16056), ('A12_t1', 'A12_t7', 16056), ('A12_t1', 'A12_t8', 16056), ('A12_t1', 'A12_t9', 16056)),
    'AlibabaLive13': (('A13_t1', 'A13_t7', 16056), ('A13_t2', 'A13_t7', 9830), ('A13_t3', 'A13_t4', 9830), ('A13_t3', 'A13_t5', 9830), ('A13_t3', 'A13_t6', 9830), ('A13_t4', 'A13_t7', 12780), ('A13_t5', 'A13_t7', 12780), ('A13_t6', 'A13_t7', 12780), ('A13_t7', 'A13_t8', 25887), ('A13_t7', 'A13_t9', 25887), ('A13_t7', 'A13_t10', 25887), ('A13_t7', 'A13_t11', 25887), ('A13_t8', 'A13_t12', 16056)),
    'AlibabaLive14': (('A14_t1', 'A14_t7', 6554), ('A14_t2', 'A14_t7', 6554), ('A14_t3', 'A14_t12', 6554), ('A14_t4', 'A14_t8', 16056), ('A14_t4', 'A14_t9', 16056), ('A14_t5', 'A14_t8', 12780), ('A14_t6', 'A14_t12', 12780), ('A14_t7', 'A14_t9', 6554), ('A14_t8', 'A14_t10', 12780), ('A14_t9', 'A14_t11', 12780), ('A14_t10', 'A14_t12', 12780), ('A14_t11', 'A14_t13', 6554), ('A14_t12', 'A14_t13', 12780), ('A14_t13', 'A14_t14', 6554)),
    'AlibabaLive15': (('A15_t1', 'A15_t6', 9830), ('A15_t2', 'A15_t7', 9830), ('A15_t3', 'A15_t9', 9830), ('A15_t4', 'A15_t8', 9830), ('A15_t5', 'A15_t9', 9830), ('A15_t6', 'A15_t9', 12780), ('A15_t7', 'A15_t9', 12780), ('A15_t8', 'A15_t9', 16056)),
    'AlibabaLive16': (('A16_t1', 'A16_t12', 12780), ('A16_t2', 'A16_t9', 9830), ('A16_t2', 'A16_t10', 9830), ('A16_t3', 'A16_t13', 9830), ('A16_t4', 'A16_t11', 6554), ('A16_t5', 'A16_t7', 6554), ('A16_t6', 'A16_t14', 9830), ('A16_t7', 'A16_t8', 6554), ('A16_t8', 'A16_t9', 6554), ('A16_t8', 'A16_t10', 6554), ('A16_t8', 'A16_t11', 6554), ('A16_t8', 'A16_t12', 6554), ('A16_t8', 'A16_t14', 6554), ('A16_t9', 'A16_t12', 6554), ('A16_t10', 'A16_t13', 6554), ('A16_t11', 'A16_t14', 6554), ('A16_t12', 'A16_t15', 6554), ('A16_t13', 'A16_t16', 6554), ('A16_t14', 'A16_t16', 9830), ('A16_t15', 'A16_t16', 6554)),
    'AlibabaLive17': (('A17_t1', 'A17_t7', 6554), ('A17_t2', 'A17_t17', 6554), ('A17_t3', 'A17_t8', 6554), ('A17_t4', 'A17_t9', 6554), ('A17_t5', 'A17_t14', 6554), ('A17_t6', 'A17_t10', 6554), ('A17_t7', 'A17_t17', 6554), ('A17_t8', 'A17_t11', 6554), ('A17_t9', 'A17_t12', 6554), ('A17_t10', 'A17_t15', 6554), ('A17_t11', 'A17_t13', 6554), ('A17_t12', 'A17_t14', 6554), ('A17_t13', 'A17_t17', 6554), ('A17_t14', 'A17_t15', 6554), ('A17_t15', 'A17_t16', 6554), ('A17_t16', 'A17_t17', 6554), ('A17_t17', 'A17_t18', 6554)),
    'AlibabaLive18': (('A18_t1', 'A18_t3', 9830), ('A18_t2', 'A18_t4', 9830), ('A18_t2', 'A18_t5', 9830), ('A18_t2', 'A18_t6', 9830), ('A18_t2', 'A18_t7', 9830), ('A18_t2', 'A18_t8', 9830), ('A18_t3', 'A18_t9', 16056), ('A18_t4', 'A18_t10', 16056), ('A18_t5', 'A18_t11', 16056), ('A18_t6', 'A18_t12', 16056), ('A18_t7', 'A18_t13', 16056), ('A18_t8', 'A18_t14', 16056), ('A18_t9', 'A18_t15', 16056), ('A18_t10', 'A18_t15', 16056), ('A18_t11', 'A18_t15', 16056), ('A18_t12', 'A18_t15', 16056), ('A18_t13', 'A18_t15', 16056), ('A18_t14', 'A18_t15', 16056)),
    'AlibabaLive19': (('A19_t1', 'A19_t11', 6554), ('A19_t2', 'A19_t18', 6554), ('A19_t3', 'A19_t12', 6554), ('A19_t4', 'A19_t18', 6554), ('A19_t5', 'A19_t13', 6554), ('A19_t6', 'A19_t18', 6554), ('A19_t7', 'A19_t14', 6554), ('A19_t8', 'A19_t18', 6554), ('A19_t9', 'A19_t15', 6554), ('A19_t10', 'A19_t17', 6554), ('A19_t11', 'A19_t18', 6554), ('A19_t12', 'A19_t18', 6554), ('A19_t13', 'A19_t18', 6554), ('A19_t14', 'A19_t18', 6554), ('A19_t15', 'A19_t16', 6554), ('A19_t16', 'A19_t17', 6554), ('A19_t17', 'A19_t18', 6554)),
    'AlibabaLive20': (('A20_t1', 'A20_t11', 9830), ('A20_t2', 'A20_t6', 9830), ('A20_t2', 'A20_t11', 9830), ('A20_t3', 'A20_t7', 11469), ('A20_t3', 'A20_t11', 11469), ('A20_t4', 'A20_t8', 9830), ('A20_t5', 'A20_t9', 9830), ('A20_t5', 'A20_t13', 9830), ('A20_t6', 'A20_t14', 17695), ('A20_t7', 'A20_t10', 16056), ('A20_t8', 'A20_t13', 12780), ('A20_t9', 'A20_t11', 16056), ('A20_t10', 'A20_t13', 12780), ('A20_t11', 'A20_t12', 19333), ('A20_t12', 'A20_t16', 16056), ('A20_t13', 'A20_t14', 20972), ('A20_t14', 'A20_t15', 19333), ('A20_t15', 'A20_t16', 16056)),
}


def _seed(inputData):
    value = inputData.get("seed", 0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"seed must be numeric, got {type(value).__name__}")
    return int(value)


def _buffer(size, seed):
    target = int(size)
    key = (target, seed % 251)
    if key not in _BASE:
        total_cached = sum(int(arr.nbytes) for arr in _BASE.values())
        while _BASE and total_cached + target > _MAX_CACHE_BYTES:
            oldest_key = next(iter(_BASE))
            removed = _BASE.pop(oldest_key)
            total_cached -= int(removed.nbytes)
        pattern = (np.arange(65_536, dtype=np.uint32) % 251).astype(np.uint8)
        _BASE[key] = np.resize(pattern, target)
    return _BASE[key]


def _capture(inputData, size):
    seed = _seed(inputData)
    buffer = _buffer(int(size), seed)
    inputData["digest"] = hashlib.sha256(buffer[::16].tobytes()).hexdigest()[:16]
    inputData["bytes"] = int(buffer.size)
    return inputData


def _copy(inputData, size):
    source = _buffer(int(size), _seed(inputData))
    destination = np.empty_like(source)
    np.copyto(destination, source)
    inputData["copied"] = int(destination.size)
    inputData["checksum"] = int(destination[::4096].sum())
    return inputData


def _hash(inputData, size):
    buffer = _buffer(int(size), _seed(inputData))
    inputData["sha256"] = hashlib.sha256(buffer.tobytes()).hexdigest()[:16]
    inputData["bytes"] = int(buffer.size)
    return inputData


def _json(inputData, size):
    seed = _seed(inputData)
    records = max(1, int(size) // 64)
    rng = np.random.default_rng(seed + 3)
    body = [{"i": int(i), "v": float(v)} for i, v in zip(range(records), rng.random(records))]
    encoded = jsonlib.dumps(body)
    decoded = jsonlib.loads(encoded)
    inputData["records"] = len(decoded)
    inputData["json_bytes"] = len(encoded)
    return inputData


def _filter(inputData, size):
    rng = np.random.default_rng(_seed(inputData) + 5)
    values = rng.integers(0, 256, int(size), dtype=np.uint8)
    kept = values[values > 128]
    inputData["kept"] = int(kept.size)
    inputData["total"] = int(values.size)
    return inputData


def _reduce(inputData, size):
    rng = np.random.default_rng(_seed(inputData) + 7)
    values = rng.random(int(size)).astype(np.float64)
    inputData["sum"] = round(float(values.sum()), 6)
    inputData["count"] = int(values.size)
    return inputData


def _matmul(inputData, size):
    n = max(2, int(size))
    rng = np.random.default_rng(_seed(inputData) + 11)
    left = rng.standard_normal((n, n)).astype(np.float32)
    right = rng.standard_normal((n, n)).astype(np.float32)
    product = left @ right
    inputData["n"] = n
    inputData["trace"] = round(float(np.trace(product)), 4)
    return inputData


def _conv(inputData, size):
    windows = max(1, int(size))
    rng = np.random.default_rng(_seed(inputData) + 13)
    bank = rng.standard_normal((windows, 48 * 48)).astype(np.float32)
    scores = None
    for width in (32, 64, 64):
        weights = rng.standard_normal((bank.shape[1], width)).astype(np.float32)
        scores = bank @ weights
        np.maximum(scores, 0.0, out=scores)
    inputData["windows"] = windows
    inputData["score"] = round(float(scores.max()), 4)
    return inputData


KINDS = {
    "capture": _capture,
    "copy": _copy,
    "hash": _hash,
    "json": _json,
    "filter": _filter,
    "reduce": _reduce,
    "matmul": _matmul,
    "conv": _conv,
}


class CatalogueTask(BaseTask):
    """One catalogue or Alibaba stage: ``(kind, size, repeats)`` with ``<= 24 MiB`` buffer cap."""

    def __init__(self, taskName):
        if taskName not in TASK_TABLE:
            raise KeyError(f"{taskName!r} is not in the catalogue task table")
        plan = TASK_TABLE[taskName]
        if len(plan) == 2:
            kind, size = plan
            repeats = 1
        else:
            kind, size, repeats = plan[:3]
        spec = TASK_SPEC_TABLE.get(taskName)
        super().__init__(
            taskID=400 + list(TASK_TABLE).index(taskName),
            taskName=taskName,
        )
        self.kind = kind
        self.size = int(size)
        self.repeats = max(1, int(repeats))
        self.declared_ms = float(spec[1]) if spec is not None else 0.0
        self.output_bytes = int(spec[2]) if spec is not None else 0

    def exec(self, inputData):
        result = inputData
        for _ in range(self.repeats):
            result = KINDS[self.kind](result, self.size)
        return result
