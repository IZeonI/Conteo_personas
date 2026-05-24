# Modelos recomendados

## SSD + ResNet50 FPN (TensorFlow 1)

Fuente recomendada para este proyecto:

```text
https://download.tensorflow.org/models/object_detection/ssd_resnet50_v1_fpn_shared_box_predictor_640x640_coco14_sync_2018_07_03.tar.gz
```

Este paquete corresponde al modelo `ssd_resnet_50_fpn_coco` del TensorFlow 1 Detection Model Zoo. Al extraerlo, los archivos utiles para OpenCV DNN son:

```text
frozen_inference_graph.pb
graph.pbtxt
pipeline.config
```

El archivo `graph.pbtxt` puede no venir dentro del `.tar.gz`. En ese caso se genera con el script oficial de OpenCV `tf_text_graph_ssd.py`, usando como entrada el `frozen_inference_graph.pb` y el `pipeline.config`.

Colocalos asi:

```text
models/ssd_resnet50_v1_fpn/
  frozen_inference_graph.pb
  graph.pbtxt
  pipeline.config
```

Para generar `graph.pbtxt`, descarga estos dos scripts del repositorio de OpenCV y ponlos temporalmente en la misma carpeta, por ejemplo `tools/opencv_dnn/`:

```text
https://github.com/opencv/opencv/blob/4.x/samples/dnn/tf_text_graph_ssd.py
https://github.com/opencv/opencv/blob/4.x/samples/dnn/tf_text_graph_common.py
```

Luego ejecuta:

```powershell
python tools/opencv_dnn/tf_text_graph_ssd.py `
  --input models/ssd_resnet50_v1_fpn/frozen_inference_graph.pb `
  --config models/ssd_resnet50_v1_fpn/pipeline.config `
  --output models/ssd_resnet50_v1_fpn/graph.pbtxt
```

Despues ajusta `configs/default.yaml`:

```yaml
model:
  path: models/ssd_resnet50_v1_fpn/frozen_inference_graph.pb
  config: models/ssd_resnet50_v1_fpn/graph.pbtxt
  framework: tensorflow
  input_width: 640
  input_height: 640
  scale: 1.0
```

## Alternativa ONNX

Si necesitas probar el flujo sin TensorFlow, puedes usar un SSD en formato ONNX desde Hugging Face:

```text
https://huggingface.co/onnxmodelzoo/ssd-10/tree/main
```

Nota: esta alternativa es SSD, pero no ResNet50. Sirve para validar la tuberia del proyecto.
