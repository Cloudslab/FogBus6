class CannotBindAddr(Exception):
    def __init__(self):
        super().__init__("can not bind address")
