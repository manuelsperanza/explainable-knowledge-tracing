class BaseDiceWrapper[ModelT]:
    def __init__(self, model: ModelT, sequence_len: int) -> None:
        self.model        = model
        self.sequence_len = sequence_len
