import React, { useState, useEffect, useCallback } from 'react';
import ImageUploader from './components/ImageUploader';
import ProcessButton from './components/ProcessButton';
import ProgressIndicator from './components/ProgressIndicator';
import ResultExperience from './components/ResultExperience';
import StyleSelector from './components/StyleSelector';
import StainedGlassToggle from './components/StainedGlassToggle';
import LineArtConverter from './components/LineArtConverter';
import CustomColorPicker from './components/CustomColorPicker';
import ImageHistory from './components/ImageHistory';
import EducationalPage from './components/EducationalPage';
import GalleryPage from './components/GalleryPage';
import {
  processImageWithProgress,
  recolorImage,
  checkServerStatus,
} from './services/api';
import { saveImageToHistory } from './components/ImageHistory';

function App() {
  // --- Image state ---
  const [selectedImage, setSelectedImage] = useState(null);
  const [processedImage, setProcessedImage] = useState(null);
  const [stats, setStats] = useState(null);
  const [animation, setAnimation] = useState(null);
  const [aiPalette, setAiPalette] = useState(null);
  const [aiNote, setAiNote] = useState(null);
  const [lineartImage, setLineartImage] = useState(null);
  const [originalUrl, setOriginalUrl] = useState(null);
  const [error, setError] = useState(null);

  // --- Processing state ---
  const [isProcessing, setIsProcessing] = useState(false);
  const [progressStage, setProgressStage] = useState(null);
  const [progressPercent, setProgressPercent] = useState(null);
  const [isRecoloring, setIsRecoloring] = useState(false);

  // --- Session (for recolor) ---
  const [sessionId, setSessionId] = useState(null);

  // --- Settings ---
  const [selectedStyle, setSelectedStyle] = useState('vibrant');
  const [stainedGlassEnabled, setStainedGlassEnabled] = useState(false);
  const [lineArtEnabled, setLineArtEnabled] = useState(false);
  const [lineArtSettings, setLineArtSettings] = useState({
    lineThickness: 'medium',
    detailLevel: 'detailed',
    contrast: 1.0,
  });
  const [customColorsEnabled, setCustomColorsEnabled] = useState(false);
  const [customColors, setCustomColors] = useState([
    [220, 20, 60],
    [0, 191, 255],
    [50, 205, 50],
    [255, 215, 0],
  ]);

  // --- Pages ---
  const [serverStatus, setServerStatus] = useState(null);
  const [showEducationalPage, setShowEducationalPage] = useState(false);
  const [showGalleryPage, setShowGalleryPage] = useState(false);

  // Check server on mount
  useEffect(() => {
    checkServerStatus()
      .then(() => setServerStatus('connected'))
      .catch(() => setServerStatus('disconnected'));
  }, []);

  // ------------------------------------------------------------------
  // Handlers
  // ------------------------------------------------------------------

  const handleImageSelect = (imageFile) => {
    setSelectedImage(imageFile);
    setProcessedImage(null);
    setStats(null);
    setAnimation(null);
    setLineartImage(null);
    setAiPalette(null);
    setAiNote(null);
    setOriginalUrl(imageFile ? URL.createObjectURL(imageFile) : null);
    setError(null);
    setSessionId(null);
    setProgressStage(null);
    setProgressPercent(null);
  };

  const getCurrentSettings = useCallback(
    () => ({
      style: selectedStyle,
      stainedGlass: stainedGlassEnabled,
      lineArt: lineArtEnabled ? lineArtSettings : { enabled: false },
      customColors: customColorsEnabled ? customColors : null,
    }),
    [selectedStyle, stainedGlassEnabled, lineArtEnabled, lineArtSettings, customColorsEnabled, customColors]
  );

  // Full pipeline processing (with streaming progress)
  const handleProcess = async () => {
    if (!selectedImage) {
      setError('Please select an image first');
      return;
    }

    try {
      await checkServerStatus();
      setServerStatus('connected');
    } catch (err) {
      setServerStatus('disconnected');
      setError(
        'Server is not available. Please ensure the backend is running on port 8000.'
      );
      return;
    }

    setIsProcessing(true);
    setError(null);
    setProgressStage('Starting…');
    setProgressPercent(0);

    try {
      const result = await processImageWithProgress(
        selectedImage,
        {
          style: selectedStyle,
          stainedGlassEnabled: false, // stained glass handled on frontend
          lineArtSettings: lineArtEnabled
            ? { enabled: true, ...lineArtSettings }
            : null,
          customColors: customColorsEnabled ? customColors : null,
        },
        // Progress callback
        (stage, pct) => {
          setProgressStage(stage);
          setProgressPercent(pct);
        }
      );

      if (!result || !result.image) {
        throw new Error('Server returned invalid response - no image data');
      }

      setProcessedImage(result.image);
      setStats(result.stats);
      setSessionId(result.session_id || null);
      setAnimation(result.animation || null);
      setLineartImage(result.lineart || null);
      setAiPalette(result.ai_palette || null);
      setAiNote(result.ai_error || null);

      try {
        saveImageToHistory(result.image, getCurrentSettings(), result.stats);
      } catch (err) {
        console.warn('Failed to save to history:', err);
      }
    } catch (err) {
      let errorMessage = err.message || 'Failed to process image';

      if (errorMessage.includes('too large') || errorMessage.includes('size')) {
        errorMessage =
          'Image is too large. Please use an image smaller than 50MB or 10000×10000px.';
      } else if (
        errorMessage.includes('format') ||
        errorMessage.includes('Invalid')
      ) {
        errorMessage = 'Invalid image format. Please use PNG, JPG, or JPEG.';
      } else if (
        errorMessage.includes('timeout') ||
        errorMessage.includes('long')
      ) {
        errorMessage =
          'Processing took too long. Try a smaller image or disable some effects.';
      } else if (
        errorMessage.includes('Network') ||
        errorMessage.includes('Cannot connect')
      ) {
        errorMessage =
          'Cannot connect to server. Please ensure the backend is running.';
      }

      setError(errorMessage);
      console.error('Processing error:', err);
    } finally {
      setIsProcessing(false);
      setProgressStage(null);
      setProgressPercent(null);
    }
  };

  // Fast recolor using cached pipeline data
  const handleRecolor = async () => {
    if (!sessionId) return;

    setIsRecoloring(true);
    setError(null);

    try {
      const result = await recolorImage(
        sessionId,
        selectedStyle,
        customColorsEnabled ? customColors : null
      );

      setProcessedImage(result.image);
      setStats(result.stats);
      // session_id stays the same

      if (result.region_colors) {
        setAnimation((prev) =>
          prev ? { ...prev, region_colors: result.region_colors } : prev
        );
      }

      try {
        saveImageToHistory(result.image, getCurrentSettings(), result.stats);
      } catch (err) {
        console.warn('Failed to save to history:', err);
      }
    } catch (err) {
      if (err.message === 'SESSION_EXPIRED') {
        setSessionId(null);
        setError(
          'Recolor session expired. Click "Color Image" to re-process.'
        );
      } else {
        setError(err.message || 'Recolor failed');
      }
      console.error('Recolor error:', err);
    } finally {
      setIsRecoloring(false);
    }
  };

  const handleStyleChange = (style) => {
    setSelectedStyle(style);
  };

  const handleStainedGlassToggle = (enabled) => {
    setStainedGlassEnabled(enabled);
  };

  const handleLineArtToggle = (enabled) => {
    setLineArtEnabled(enabled);
  };

  const handleLineArtSettingsChange = (newSettings) => {
    setLineArtSettings(newSettings);
  };

  const handleCustomColorsToggle = (enabled) => {
    setCustomColorsEnabled(enabled);
  };

  const handleCustomColorsChange = (colors) => {
    setCustomColors(colors);
  };

  const handleSelectHistoryItem = (item) => {
    setProcessedImage(item.image);
    setStats(item.stats);
    setAnimation(null);
    setLineartImage(null);
    setSessionId(null); // history items don't have a recolor session
    if (item.settings) {
      setSelectedStyle(item.settings.style || 'vibrant');
      setStainedGlassEnabled(item.settings.stainedGlass || false);
      if (item.settings.lineArt?.enabled) {
        setLineArtEnabled(true);
        setLineArtSettings({
          lineThickness: item.settings.lineArt.lineThickness || 'medium',
          detailLevel: item.settings.lineArt.detailLevel || 'detailed',
          contrast: item.settings.lineArt.contrast || 1.0,
        });
      } else {
        setLineArtEnabled(false);
      }
      if (item.settings.customColors) {
        setCustomColorsEnabled(true);
        setCustomColors(item.settings.customColors);
      } else {
        setCustomColorsEnabled(false);
      }
    }
  };

  // ------------------------------------------------------------------
  // Pages
  // ------------------------------------------------------------------

  if (showEducationalPage) {
    return <EducationalPage onBack={() => setShowEducationalPage(false)} />;
  }
  if (showGalleryPage) {
    return <GalleryPage onBack={() => setShowGalleryPage(false)} />;
  }

  // ------------------------------------------------------------------
  // Render
  // ------------------------------------------------------------------

  return (
    <div className="App">
      <header className="App-header">
        <h1>Four Color Theorem</h1>
        <div className="color-rule" aria-hidden="true">
          <span /><span /><span /><span />
        </div>
        <p className="subtitle">
          Any map can be colored with four colors so that no two adjacent
          regions match. Upload an image and watch the proof at work.
        </p>
        <nav className="header-nav">
          <button
            className="header-link"
            onClick={() => setShowEducationalPage(true)}
          >
            How it works
          </button>
          <button
            className="header-link"
            onClick={() => setShowGalleryPage(true)}
          >
            Example gallery
          </button>
        </nav>
      </header>

      <main className="App-main">
        {serverStatus === 'disconnected' && (
          <div className="server-warning">
            <strong>Server not connected.</strong>
            <p style={{ margin: '6px 0 0 0' }}>
              Start the backend with <code>python app.py</code> in the
              backend folder, then reload this page.
            </p>
          </div>
        )}

        <div className="upload-section">
          <ImageUploader onImageSelect={handleImageSelect} />
          {selectedImage && (
            <div className="preview-section">
              <h3>Original Image</h3>
              <img
                src={originalUrl || URL.createObjectURL(selectedImage)}
                alt="Selected"
                className="preview-image"
              />
            </div>
          )}
        </div>

        {selectedImage && (
          <div className="controls-section">
            <StyleSelector
              selectedStyle={selectedStyle}
              onStyleChange={handleStyleChange}
            />

            <CustomColorPicker
              enabled={customColorsEnabled}
              onToggle={handleCustomColorsToggle}
              colors={customColors}
              onColorsChange={handleCustomColorsChange}
            />

            <LineArtConverter
              enabled={lineArtEnabled}
              onToggle={handleLineArtToggle}
              settings={lineArtSettings}
              onSettingsChange={handleLineArtSettingsChange}
            />

            <StainedGlassToggle
              enabled={stainedGlassEnabled}
              onToggle={handleStainedGlassToggle}
            />

            <ProcessButton
              onProcess={handleProcess}
              disabled={isProcessing || isRecoloring}
            />

            {/* Recolor button: shown when there's a cached session */}
            {sessionId && processedImage && (
              <button
                className="process-button recolor-button"
                onClick={handleRecolor}
                disabled={isProcessing || isRecoloring}
              >
                {isRecoloring ? 'Recoloring…' : 'Recolor with selected palette'}
              </button>
            )}
          </div>
        )}

        <ImageHistory onSelectHistoryItem={handleSelectHistoryItem} />

        {isProcessing && (
          <ProgressIndicator
            progress={progressPercent}
            stage={progressStage}
          />
        )}

        {aiPalette && (
          <div className="ai-palette-panel">
            {aiPalette.subject && (
              <div className="ai-palette-head">
                <span className="ai-palette-label">Claude identified</span>
                <span className="ai-palette-subject">{aiPalette.subject}</span>
              </div>
            )}
            <div className="ai-palette-swatches">
              {aiPalette.colors.map((c, i) => (
                <div key={i} className="ai-swatch">
                  <span
                    className="ai-palette-swatch"
                    style={{ background: `rgb(${c[0]}, ${c[1]}, ${c[2]})` }}
                    title={`rgb(${c[0]}, ${c[1]}, ${c[2]})`}
                  />
                  {aiPalette.roles && aiPalette.roles[i] && (
                    <span className="ai-swatch-role">{aiPalette.roles[i]}</span>
                  )}
                </div>
              ))}
            </div>
            <p className="ai-palette-meta">
              <span className="ai-palette-name">{aiPalette.name}</span>
              {aiPalette.rationale && <> — {aiPalette.rationale}</>}
            </p>
          </div>
        )}
        {aiNote && <p className="ai-palette-note">{aiNote}</p>}

        {error && (
          <div className="error-message">
            <p>Error: {error}</p>
          </div>
        )}

        {processedImage && (
          <ResultExperience
            image={processedImage}
            stats={stats}
            animation={animation}
            lineart={lineartImage}
            originalUrl={originalUrl}
            defaultTab={
              stainedGlassEnabled ? 'glass' : animation ? 'animation' : 'result'
            }
          />
        )}
      </main>

      <footer className="App-footer">
        <p>
          Upload a coloring book style image to automatically color it with 4
          colors
        </p>
      </footer>
    </div>
  );
}

export default App;