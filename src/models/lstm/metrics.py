
import tensorflow as tf
from tensorflow import Tensor, boolean_mask, not_equal, reshape
from tensorflow.keras.metrics import AUC

MASK_VALUE = -1.0


class CustomAUC(AUC):
    """Custom AUC that ignores masked values (-1.0)."""
    def __init__(self) -> None:
        super().__init__(name="auc")

    def update_state(  # type: ignore[override]
        self, y_true: Tensor, y_pred: Tensor,
        sample_weight: Tensor | None = None,
    ) -> None:
        # Flatten from (B, T, 1) to (B*T,) and keep only valid entries.
        y_true_flat = reshape(y_true, [-1])
        y_pred_flat = reshape(y_pred, [-1])

        valid_mask = not_equal(y_true_flat, MASK_VALUE)
        y_true_valid = boolean_mask(y_true_flat, valid_mask)
        y_pred_valid = boolean_mask(y_pred_flat, valid_mask)

        # Safe to call even if the batch has no valid entries.
        super().update_state(
            y_true=y_true_valid,
            y_pred=y_pred_valid,
            sample_weight=sample_weight,
        )

def custom_binary_crossentropy(y_true: Tensor, y_pred: Tensor) -> Tensor:
    """Binary crossentropy loss that ignores masked values."""
    # Flatten to a simple vector so the loss works in graph mode.
    y_true = tf.reshape(y_true, [-1])
    y_pred = tf.reshape(y_pred, [-1])

    # Create mask: 1 where y_true != MASK_VALUE, 0 elsewhere
    mask = tf.cast(tf.not_equal(y_true, MASK_VALUE), y_true.dtype)

    # Replace masked values with 0 before computing loss (avoid invalid values)
    y_true_masked = tf.where(tf.equal(y_true, MASK_VALUE), 0.0, y_true)

    # Compute loss on safe values
    loss = tf.keras.losses.binary_crossentropy(y_true_masked, y_pred)

    # Apply mask to loss
    masked_loss = loss * mask

    # Return mean of non-masked values
    return tf.reduce_sum(masked_loss) / (tf.reduce_sum(mask) + 1e-9)
