from dataclasses import dataclass


@dataclass(frozen=True)
class Vector:
    """Hold an embedding vector together with the ID of the model that made it.

    A store refuses a vector of another model, so vectors of two models never mix.

    Attributes:
        model_id: The ID of the embedding model that made the vector.
        values: The values of the vector, one per dimension of the model.
    """

    model_id: str
    values: tuple[float, ...]
