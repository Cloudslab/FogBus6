from threading import Lock


class SequenceMedian:
    def __init__(self, sequence: list[int] = None, maxRecordNumber: int = 100):
        self.__lock = Lock()
        self.maxRecordNumber = maxRecordNumber
        if sequence is None:
            self.index = 0
            self.sequence: list[int] = [0 for _ in range(self.maxRecordNumber)]
            self._count = 0
        else:
            self.index = len(sequence)
            self.sequence = sequence
            self._count = min(self.maxRecordNumber, len(sequence))
        self._updated = False

    def update(self, value):
        with self.__lock:
            self.sequence[self.index] = value
            self.index += 1
            if self.index >= self.maxRecordNumber:
                self.index = 0
            self._count = min(self.maxRecordNumber, self._count + 1)
            self._updated = True

    def median(self):
        with self.__lock:
            count = self._count
            if count == 0:
                return self.sequence[0]
            sequence = self.sequence[:count]
        sortedSequence = sorted(sequence)
        return sortedSequence[len(sortedSequence) >> 1]

    def __str__(self):
        return str(self.median())
