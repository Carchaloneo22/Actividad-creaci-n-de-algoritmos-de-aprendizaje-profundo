import React, { useState, useRef, useEffect } from 'react';
import { AlertCircle, CheckCircle, RotateCcw, Download } from 'lucide-react';

const DysgraphiaDetector = () => {
  const canvasRef = useRef(null);
  const [isDrawing, setIsDrawing] = useState(false);
  const [strokes, setStrokes] = useState([]);
  const [currentStroke, setCurrentStroke] = useState([]);
  const [analysis, setAnalysis] = useState(null);
  const [prompt, setPrompt] = useState('Escribe la letra "A"');

  const prompts = [
    'Escribe la letra "A"',
    'Escribe la letra "E"',
    'Escribe tu nombre',
    'Dibuja un círculo',
    'Dibuja una línea recta'
  ];

  useEffect(() => {
    const canvas = canvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext('2d');
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.lineWidth = 3;
    }
  }, []);

  const getCoordinates = (e) => {
    const canvas = canvasRef.current;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;

    if (e.touches) {
      return {
        x: (e.touches[0].clientX - rect.left) * scaleX,
        y: (e.touches[0].clientY - rect.top) * scaleY
      };
    }
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY
    };
  };

  const startDrawing = (e) => {
    e.preventDefault();
    const coords = getCoordinates(e);
    setIsDrawing(true);
    setCurrentStroke([{ x: coords.x, y: coords.y, t: Date.now() }]);
  };

  const draw = (e) => {
    if (!isDrawing) return;
    e.preventDefault();

    const coords = getCoordinates(e);
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');

    ctx.strokeStyle = '#2563eb';
    ctx.beginPath();
    
    if (currentStroke.length > 0) {
      const lastPoint = currentStroke[currentStroke.length - 1];
      ctx.moveTo(lastPoint.x, lastPoint.y);
      ctx.lineTo(coords.x, coords.y);
      ctx.stroke();
    }

    setCurrentStroke(prev => [...prev, { x: coords.x, y: coords.y, t: Date.now() }]);
  };

  const stopDrawing = () => {
    if (isDrawing && currentStroke.length > 0) {
      setStrokes(prev => [...prev, currentStroke]);
      setCurrentStroke([]);
    }
    setIsDrawing(false);
  };

  const analyzeDrawing = () => {
    if (strokes.length === 0) {
      alert('Por favor, dibuja algo primero');
      return;
    }

    const features = extractFeatures(strokes);
    const result = detectDysgraphia(features);
    setAnalysis(result);
  };

  const extractFeatures = (strokesData) => {
    let totalLength = 0;
    let totalTime = 0;
    let pressureVariations = [];
    let directionChanges = 0;
    let tremor = 0;
    let allPoints = [];

    strokesData.forEach(stroke => {
      if (stroke.length < 2) return;

      allPoints.push(...stroke);

      for (let i = 1; i < stroke.length; i++) {
        const dx = stroke[i].x - stroke[i-1].x;
        const dy = stroke[i].y - stroke[i-1].y;
        const dist = Math.sqrt(dx * dx + dy * dy);
        totalLength += dist;

        if (i > 1) {
          const prevDx = stroke[i-1].x - stroke[i-2].x;
          const prevDy = stroke[i-1].y - stroke[i-2].y;
          const angle = Math.atan2(dy, dx) - Math.atan2(prevDy, prevDx);
          if (Math.abs(angle) > Math.PI / 4) directionChanges++;
          if (dist < 2 && dist > 0) tremor++;
        }
      }

      const strokeTime = stroke[stroke.length - 1].t - stroke[0].t;
      totalTime += strokeTime;
      pressureVariations.push(stroke.length / (strokeTime + 1));
    });

    const avgSpeed = totalLength / (totalTime + 1);
    const tremorRatio = tremor / allPoints.length;
    const directionChangeRatio = directionChanges / allPoints.length;

    // Calcular uniformidad del trazo
    let spacingVariance = 0;
    if (allPoints.length > 1) {
      const spacings = [];
      for (let i = 1; i < allPoints.length; i++) {
        const dx = allPoints[i].x - allPoints[i-1].x;
        const dy = allPoints[i].y - allPoints[i-1].y;
        spacings.push(Math.sqrt(dx * dx + dy * dy));
      }
      const avgSpacing = spacings.reduce((a, b) => a + b, 0) / spacings.length;
      spacingVariance = spacings.reduce((sum, s) => sum + Math.pow(s - avgSpacing, 2), 0) / spacings.length;
    }

    return {
      speed: avgSpeed,
      tremor: tremorRatio,
      directionChanges: directionChangeRatio,
      strokeCount: strokesData.length,
      spacingVariance: spacingVariance,
      totalPoints: allPoints.length
    };
  };

  const detectDysgraphia = (features) => {
    const indicators = {
      tremor: features.tremor > 0.15,
      slowSpeed: features.speed < 0.5,
      excessiveChanges: features.directionChanges > 0.3,
      poorSpacing: features.spacingVariance > 100,
      inconsistentPressure: features.strokeCount > 10
    };

    const score = Object.values(indicators).filter(Boolean).length;
    const severity = score >= 4 ? 'alta' : score >= 3 ? 'media' : score >= 2 ? 'baja' : 'normal';

    return {
      severity,
      score,
      indicators,
      features,
      recommendations: getRecommendations(severity, indicators)
    };
  };

  const getRecommendations = (severity, indicators) => {
    const recs = [];
    
    if (indicators.tremor) {
      recs.push('Ejercicios de control motor fino y estabilidad de muñeca');
    }
    if (indicators.slowSpeed) {
      recs.push('Práctica de trazos fluidos y continuos');
    }
    if (indicators.excessiveChanges) {
      recs.push('Ejercicios de seguimiento de patrones simples');
    }
    if (indicators.poorSpacing) {
      recs.push('Trabajo con líneas guía y espaciado visual');
    }
    if (indicators.inconsistentPressure) {
      recs.push('Ejercicios de presión controlada con diferentes herramientas');
    }

    if (recs.length === 0) {
      recs.push('Continuar con práctica regular de escritura');
    }

    return recs;
  };

  const clearCanvas = () => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    setStrokes([]);
    setCurrentStroke([]);
    setAnalysis(null);
  };

  const exportData = () => {
    const data = {
      prompt,
      strokes,
      analysis,
      timestamp: new Date().toISOString()
    };
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `disgrafía-analisis-${Date.now()}.json`;
    a.click();
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 to-indigo-100 p-4">
      <div className="max-w-4xl mx-auto">
        <div className="bg-white rounded-2xl shadow-xl p-6 mb-6">
          <h1 className="text-3xl font-bold text-gray-800 mb-2">
            Sistema de Detección de Disgrafía
          </h1>
          <p className="text-gray-600">
            Dibuja en el lienzo siguiendo las instrucciones para analizar patrones de escritura
          </p>
        </div>

        <div className="bg-white rounded-2xl shadow-xl p-6 mb-6">
          <div className="mb-4">
            <label className="block text-sm font-medium text-gray-700 mb-2">
              Ejercicio actual:
            </label>
            <select
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              className="w-full p-3 border-2 border-gray-300 rounded-lg focus:border-blue-500 focus:outline-none"
            >
              {prompts.map((p, i) => (
                <option key={i} value={p}>{p}</option>
              ))}
            </select>
          </div>

          <div className="bg-blue-50 border-2 border-blue-200 rounded-lg p-4 mb-4">
            <p className="text-lg font-semibold text-blue-800 text-center">
              {prompt}
            </p>
          </div>

          <canvas
            ref={canvasRef}
            width={800}
            height={400}
            onMouseDown={startDrawing}
            onMouseMove={draw}
            onMouseUp={stopDrawing}
            onMouseLeave={stopDrawing}
            onTouchStart={startDrawing}
            onTouchMove={draw}
            onTouchEnd={stopDrawing}
            className="w-full border-4 border-gray-300 rounded-lg cursor-crosshair bg-white touch-none"
          />

          <div className="flex gap-3 mt-4">
            <button
              onClick={analyzeDrawing}
              className="flex-1 bg-blue-600 hover:bg-blue-700 text-white font-semibold py-3 px-6 rounded-lg transition"
            >
              Analizar Escritura
            </button>
            <button
              onClick={clearCanvas}
              className="bg-gray-500 hover:bg-gray-600 text-white font-semibold py-3 px-6 rounded-lg transition flex items-center gap-2"
            >
              <RotateCcw size={20} />
              Limpiar
            </button>
            {analysis && (
              <button
                onClick={exportData}
                className="bg-green-600 hover:bg-green-700 text-white font-semibold py-3 px-6 rounded-lg transition flex items-center gap-2"
              >
                <Download size={20} />
                Exportar
              </button>
            )}
          </div>
        </div>

        {analysis && (
          <div className="bg-white rounded-2xl shadow-xl p-6">
            <h2 className="text-2xl font-bold text-gray-800 mb-4">Resultados del Análisis</h2>
            
            <div className={`p-4 rounded-lg mb-6 ${
              analysis.severity === 'alta' ? 'bg-red-100 border-2 border-red-300' :
              analysis.severity === 'media' ? 'bg-yellow-100 border-2 border-yellow-300' :
              analysis.severity === 'baja' ? 'bg-orange-100 border-2 border-orange-300' :
              'bg-green-100 border-2 border-green-300'
            }`}>
              <div className="flex items-center gap-3 mb-2">
                {analysis.severity === 'normal' ? (
                  <CheckCircle className="text-green-600" size={28} />
                ) : (
                  <AlertCircle className={
                    analysis.severity === 'alta' ? 'text-red-600' :
                    analysis.severity === 'media' ? 'text-yellow-600' :
                    'text-orange-600'
                  } size={28} />
                )}
                <h3 className="text-xl font-bold">
                  Nivel de riesgo: <span className="uppercase">{analysis.severity}</span>
                </h3>
              </div>
              <p className="text-gray-700">
                Indicadores detectados: {analysis.score} de 5
              </p>
            </div>

            <div className="grid md:grid-cols-2 gap-6 mb-6">
              <div>
                <h3 className="text-lg font-semibold text-gray-800 mb-3">Indicadores</h3>
                <div className="space-y-2">
                  {Object.entries(analysis.indicators).map(([key, value]) => (
                    <div key={key} className="flex items-center gap-2">
                      <div className={`w-4 h-4 rounded-full ${value ? 'bg-red-500' : 'bg-green-500'}`} />
                      <span className="text-gray-700">
                        {key === 'tremor' && 'Temblor en el trazo'}
                        {key === 'slowSpeed' && 'Velocidad lenta'}
                        {key === 'excessiveChanges' && 'Cambios de dirección excesivos'}
                        {key === 'poorSpacing' && 'Espaciado irregular'}
                        {key === 'inconsistentPressure' && 'Presión inconsistente'}
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              <div>
                <h3 className="text-lg font-semibold text-gray-800 mb-3">Métricas</h3>
                <div className="space-y-2 text-sm">
                  <div className="flex justify-between">
                    <span className="text-gray-600">Velocidad:</span>
                    <span className="font-medium">{analysis.features.speed.toFixed(2)} px/ms</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-600">Temblor:</span>
                    <span className="font-medium">{(analysis.features.tremor * 100).toFixed(1)}%</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-600">Cambios de dirección:</span>
                    <span className="font-medium">{(analysis.features.directionChanges * 100).toFixed(1)}%</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-600">Número de trazos:</span>
                    <span className="font-medium">{analysis.features.strokeCount}</span>
                  </div>
                </div>
              </div>
            </div>

            <div>
              <h3 className="text-lg font-semibold text-gray-800 mb-3">Recomendaciones</h3>
              <ul className="space-y-2">
                {analysis.recommendations.map((rec, i) => (
                  <li key={i} className="flex items-start gap-2">
                    <span className="text-blue-600 font-bold">•</span>
                    <span className="text-gray-700">{rec}</span>
                  </li>
                ))}
              </ul>
            </div>

            <div className="mt-6 p-4 bg-blue-50 rounded-lg border border-blue-200">
              <p className="text-sm text-gray-700">
                <strong>Nota:</strong> Este es un sistema de evaluación preliminar con fines educativos. 
                Para un diagnóstico preciso, consulte con un profesional de la salud especializado en trastornos del aprendizaje.
              </p>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export default DysgraphiaDetector;