import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

DATA_DIR = "data"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_CLASSES = 5
SEED = 42

raw_train = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, "train"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True,
    seed=SEED,
    interpolation="area",
)
raw_val = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATA_DIR, "val"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False,
    interpolation="area",
)

print("Class order:", raw_train.class_names)

augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
])

def prep(images, labels, training=False):
    images = tf.cast(images, tf.float32)
    if training:
        images = augment(images, training=True)
    return images / 255.0, labels

train_ds = raw_train.map(lambda x, y: prep(x, y, True), num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
val_ds = raw_val.map(lambda x, y: prep(x, y, False), num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

base = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
base.trainable = False

inputs = layers.Input(shape=(224, 224, 3))
x = base(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)
model = models.Model(inputs, outputs)

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=5)

base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False

model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=10)

os.makedirs("Model", exist_ok=True)
import h5py as _h5py, tensorflow as _tf
try:
    model.save("Model/mobilenet.h5")
except Exception as exc:
    print("WARN model.save failed, falling back to SavedModel + h5py weights:", exc)
    model.export("Model/mobilenet_savedmodel")
    with _h5py.File("Model/mobilenet_weights.h5", "w") as f:
        f.attrs["num_weights"] = len(model.weights)
        for i, w in enumerate(model.weights):
            val = getattr(w, "value", w)
            arr = val.numpy() if hasattr(val, "numpy") else _tf.convert_to_tensor(val).numpy()
            grp = f.create_group(f"w_{i:04d}")
            grp.attrs["path"] = getattr(w, "path", f"weight_{i}")
            grp.create_dataset("val", data=arr)
print("Export complete", model.output_shape)
