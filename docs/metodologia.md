# Metodologia del proyecto

Esta guia resume como llevar el sistema a una validacion experimental, tomando como base el marco teorico y metodologico del documento de referencia.

## 1. Adquisicion de datos visuales

Usar una camara fija o un video representativo del area a monitorear. Registrar condiciones de iluminacion, angulo, resolucion y densidad de personas, ya que estos factores afectan directamente la deteccion.

## 2. Preprocesamiento

El sistema redimensiona cada frame al tamano de entrada del modelo SSD/ResNet y normaliza los valores de pixel segun la configuracion del modelo.

## 3. Deteccion de personas

El detector procesa cada frame y conserva solo la clase `persona` con una confianza minima configurable. Despues aplica supresion de no maximos para reducir detecciones duplicadas.

## 4. Seguimiento

Cada persona detectada se representa por el centro de su caja delimitadora. El seguimiento por centroides mantiene un identificador temporal para cada persona mientras se desplaza por la escena.

## 5. Conteo e interpretacion

Una linea virtual divide la escena. Cuando un centroide cruza la linea, el sistema actualiza entradas, salidas y ocupacion estimada. Si la ocupacion supera el aforo configurado, se activa una alerta visual.

## 6. Evaluacion

Registrar conteos del sistema y compararlos contra conteo manual. Se recomienda medir:

- Error absoluto por intervalo.
- Precision aproximada de deteccion de personas.
- FPS promedio.
- Fallos por oclusion, baja iluminacion o aglomeracion.

## 7. Consideraciones eticas

El uso debe limitarse a conteos agregados y propositos de aforo o seguridad operativa. Evitar identificacion personal y almacenamiento innecesario de video.
