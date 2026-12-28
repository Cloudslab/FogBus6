import os
import sys
import warnings
from time import time

from .base import BaseTask


class ObjectDetectionYoloV7(BaseTask):
    def __init__(self):
        super().__init__(taskID=201, taskName='ObjectDetectionYolov7')
        script_path = os.path.dirname(os.path.abspath(__file__))
        yolo_dir = os.path.join(script_path, 'yolov7')
        for path in (script_path, yolo_dir):
            if path not in sys.path:
                sys.path.insert(0, path)
        try:
            from yolov7 import Yolov7
        except ImportError as exc:
            raise ImportError(
                "Optional GPL-3.0 'yolov7' dependency is not bundled in this "
                "Apache-2.0 repository. Install or bind-mount YOLOv7 under "
                f"{yolo_dir} (including yolov7-tiny.pt) or on PYTHONPATH to "
                "enable ObjectDetectionYoloV7."
            ) from exc
        self.yolov7 = Yolov7(os.path.join(script_path, 'yolov7/yolov7-tiny.pt'))
        warnings.filterwarnings("ignore", category=UserWarning)

    def exec(self,
             input_data):
        image = input_data['image']

        start_time = time()
        objects = self.yolov7.detect(image)
        computation_time = (time() - start_time) * 1000
        result = {
            'objects': objects,
            'frame_count': input_data['frame_count'],
            'computation_time': computation_time
        }
        print(f'Frame count: {input_data["frame_count"]}, objects count: {len(objects)}')
        return result
