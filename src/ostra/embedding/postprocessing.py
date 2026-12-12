from ostra.embedding.vector import Vector


def process_embedding(vector: Vector) -> Vector:
    """Process an embedding vector after the provider creates it, before it is stored or searched with.

    The ingestion pipeline calls it on each chunk vector and the search on each query vector, so that both kinds of
    vector are processed the same way. It returns the vector unchanged for now. A change to it changes the stored
    vectors, so run ostra index --reindex after the change.

    Args:
        vector: The vector that the embedding provider created.

    Returns:
        The processed vector. Keep the model ID of the input, because a store refuses a vector of another model.
    """
    return vector
