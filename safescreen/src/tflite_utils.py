"""TFLite interpreter helper: prefers the newer LiteRT package if installed, else TensorFlow's."""
def get_interpreter(**kw):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except Exception:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
    return Interpreter(**kw)
