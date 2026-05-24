# Conteo de Personas con SSD y ResNet

Proyecto base para detectar, seguir y contar personas en video usando un modelo de deteccion de objetos SSD con backbone ResNet. La estructura esta alineada con la metodologia del documento de referencia: captura de video, preprocesamiento, deteccion de personas, interpretacion del resultado, conteo de aforo y alertas por umbral.

## Objetivo

Implementar un sistema de vision por computadora capaz de:

- Detectar personas en imagenes, video o camara en tiempo real.
- Contabilizar personas presentes en escena.
- Estimar entradas y salidas mediante cruce de una linea virtual.
- Generar alertas cuando la ocupacion supera un umbral.
- Registrar resultados para validacion experimental.

## Arquitectura

```text
Entrada de video
  -> Preprocesamiento
  -> Detector SSD/ResNet
  -> Filtro de clase persona
  -> Seguimiento por centroides
  -> Conteo por linea virtual
  -> Visualizacion, alerta y CSV
```

## Requisitos

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Tambien necesitas un modelo SSD/ResNet compatible con OpenCV DNN, por ejemplo un modelo COCO exportado a ONNX o un grafo TensorFlow congelado. Coloca los archivos en `models/` y ajusta `configs/default.yaml`.

Consulta `docs/modelos.md` para ver fuentes y nombres de archivos recomendados.

## Uso rapido

Video:

```powershell
python -m person_counter.app --source data/videos/entrada.mp4 --config configs/default.yaml
```

Camara:

```powershell
python -m person_counter.app --source 0 --config configs/default.yaml
```

Guardar salida:

```powershell
python -m person_counter.app --source data/videos/entrada.mp4 --output runs/salida.mp4 --csv runs/conteo.csv
```

## Configuracion principal

Edita `configs/default.yaml`:

- `model.path`: ruta del modelo SSD/ResNet.
- `model.framework`: `onnx` o `tensorflow`.
- `model.input_width` y `model.input_height`: tamano de entrada del modelo. Para SSD ResNet50 FPN usa `640`.
- `detection.confidence_threshold`: confianza minima para aceptar detecciones.
- `detection.every_n_frames`: procesa el detector cada N frames para mejorar FPS en CPU.
- `detection.async_inference`: ejecuta SSD/ResNet en segundo plano para evitar congelamientos visibles.
- `counting.line`: linea virtual en pixeles `[x1, y1, x2, y2]`.
- `counting.max_occupancy`: aforo maximo antes de alerta.

## Validacion sugerida

Para documentar resultados como parte de la metodologia:

- Precision de deteccion: comparar personas detectadas contra conteo manual.
- Error absoluto de conteo: `abs(conteo_modelo - conteo_real)`.
- FPS promedio: verificar viabilidad en tiempo real.
- Pruebas por condiciones: iluminacion, oclusion, distancia y densidad.

## Privacidad

El sistema solo usa cajas delimitadoras y conteos agregados. Evita almacenar video crudo cuando no sea necesario y usa zonas de monitoreo justificadas, siguiendo las consideraciones eticas del marco teorico.
