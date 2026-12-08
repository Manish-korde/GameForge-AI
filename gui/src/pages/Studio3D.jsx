import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { toCreasedNormals } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import {
  BACKEND_URL,
  FRONT_FACING_SPRITES_25,
  build3DProp,
  fetch3DTemplates,
  generate3DProp,
  generate3DWalkCycle,
  texture3DPart,
} from '../services/api';
import './Pages.css';

const DEFAULT_COLOR_EDIT = {
  hue_shift: 0,
  saturation: 1.0,
  brightness: 1.0,
  contrast: 1.0,
  tint_hex: '#ffffff',
  tint_strength: 0.0,
  colorize_stops: ['#1f2937', '#d4a017', '#fef08a'],
  colorize_strength: 0.0,
};

export default function Studio3D() {
  const mountRef = useRef(null);
  const sceneRef = useRef(null);
  const rendererRef = useRef(null);
  const cameraRef = useRef(null);
  const controlsRef = useRef(null);
  const activeGroupRef = useRef(null);
  const boxHelperRef = useRef(null);
  const frameGroupsRef = useRef([]);
  const loadTokenRef = useRef(0);
  const debugViewRef = useRef('lit');
  const autoRotateRef = useRef(false);
  const selectedPartRef = useRef('');

  const [mode, setMode] = useState('prop');
  const [templates, setTemplates] = useState({});
  const [materials, setMaterials] = useState([]);
  const [presets, setPresets] = useState({});
  const [colorPresets, setColorPresets] = useState({});
  const [weightsMode, setWeightsMode] = useState('fallback');
  const [antiRepeatBlend, setAntiRepeatBlend] = useState(false);

  const [prompt, setPrompt] = useState('steel sword with leather grip');
  const [parsedChips, setParsedChips] = useState(null);
  const [selectedTemplate, setSelectedTemplate] = useState('sword');
  const [seed, setSeed] = useState(1337);

  const [propAsset, setPropAsset] = useState(null);
  const [selectedPart, setSelectedPart] = useState('blade');
  const [selectedMaterial, setSelectedMaterial] = useState('steel');
  const [lockedParts, setLockedParts] = useState({});
  const [undoStack, setUndoStack] = useState([]);

  // P1 Surface sliders
  const [bumpScale, setBumpScale] = useState(0.30);
  const [roughnessVal, setRoughnessVal] = useState(0.45);
  const [metallicVal, setMetallicVal] = useState(1.0);

  // P3 Color Editor (not GAN)
  const [colorEdit, setColorEdit] = useState({ ...DEFAULT_COLOR_EDIT });

  const [selectedCharUrl, setSelectedCharUrl] = useState(FRONT_FACING_SPRITES_25[0].url);
  const [walkSeed, setWalkSeed] = useState(42);
  const [isPlaying, setIsPlaying] = useState(true);
  const [activeFrameIdx, setActiveFrameIdx] = useState(0);
  const [walkResult, setWalkResult] = useState(null);

  const [debugView, setDebugView] = useState('lit'); // 'lit' | 'albedo' | 'normal' | 'mr' | 'wireframe'
  const [autoRotate, setAutoRotate] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [loading, setLoading] = useState(false);
  const [partLoading, setPartLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    fetch3DTemplates()
      .then((data) => {
        setTemplates(data.templates || {});
        setMaterials(data.materials || []);
        setPresets(data.presets || {});
        setColorPresets(data.color_presets || {});
        setWeightsMode(data.weights || 'fallback');
      })
      .catch(() => {});
  }, []);

  const configureTexture = (tex, isColor) => {
    if (!tex) return;
    const maxAniso = rendererRef.current ? rendererRef.current.capabilities.getMaxAnisotropy() : 8;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.anisotropy = Math.min(8, maxAniso || 8);
    tex.colorSpace = isColor ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    tex.needsUpdate = true;
  };

  const applyDebugViewAndHighlight = (group, highlightName, viewMode) => {
    const scene = sceneRef.current;
    if (boxHelperRef.current && scene) {
      scene.remove(boxHelperRef.current);
      boxHelperRef.current.dispose?.();
      boxHelperRef.current = null;
    }
    if (!group) return;

    let selectedObj = null;
    group.traverse((obj) => {
      if (!obj.isMesh) return;
      if (!obj.userData.pbrMaterial && obj.material) {
        obj.userData.pbrMaterial = obj.material;
      }
      const pbr = obj.userData.pbrMaterial;
      if (!pbr) return;

      configureTexture(pbr.map, true);
      configureTexture(pbr.normalMap, false);
      configureTexture(pbr.roughnessMap, false);
      configureTexture(pbr.metalnessMap, false);
      pbr.envMapIntensity = 0.35;
      if (pbr.normalScale) pbr.normalScale.set(0.3, 0.3);
      if (pbr.emissive) {
        pbr.emissive.setHex(0x000000);
        pbr.emissiveIntensity = 0.0;
      }

      if (viewMode === 'albedo') {
        obj.material = new THREE.MeshBasicMaterial({ map: pbr.map || null, color: 0xffffff });
      } else if (viewMode === 'normal') {
        obj.material = new THREE.MeshBasicMaterial({ map: pbr.normalMap || null, color: 0xffffff });
      } else if (viewMode === 'mr') {
        obj.material = new THREE.MeshBasicMaterial({ map: pbr.roughnessMap || pbr.metalnessMap || null, color: 0xffffff });
      } else {
        pbr.wireframe = viewMode === 'wireframe';
        obj.material = pbr;
      }

      const isSel = obj.name === highlightName || obj.parent?.name === highlightName;
      if (isSel) selectedObj = obj;
    });

    if (selectedObj && scene && viewMode === 'lit') {
      const box = new THREE.BoxHelper(selectedObj, 0x38bdf8);
      scene.add(box);
      boxHelperRef.current = box;
    }
  };

  useEffect(() => {
    debugViewRef.current = debugView;
    selectedPartRef.current = selectedPart;
    applyDebugViewAndHighlight(activeGroupRef.current, selectedPart, debugView);
    frameGroupsRef.current.forEach((grp) => applyDebugViewAndHighlight(grp, '', debugView));
  }, [debugView, selectedPart]);

  useEffect(() => {
    autoRotateRef.current = autoRotate;
  }, [autoRotate]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = container.clientWidth || 640;
    const height = container.clientHeight || 500;
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x141821);
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(45, width / height, 0.05, 100);
    camera.position.set(1.35, 0.85, 1.85);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    rendererRef.current = renderer;

    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    scene.environment = pmremGenerator.fromScene(new RoomEnvironment(), 0.04).texture;
    container.innerHTML = '';
    container.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controlsRef.current = controls;

    // Neutral studio 3-point lighting (no blue cast)
    scene.add(new THREE.AmbientLight(0xffffff, 0.55));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
    keyLight.position.set(3.5, 5.0, 4.0);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0xfffaf0, 0.55);
    fillLight.position.set(-4.0, 2.5, -3.0);
    scene.add(fillLight);

    const grid = new THREE.GridHelper(6, 12, 0x334155, 0x1e293b);
    grid.position.y = -0.65;
    scene.add(grid);

    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    const handlePointerDown = (ev) => {
      if (!activeGroupRef.current) return;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(activeGroupRef.current.children, true);
      if (hits.length > 0) {
        const hitObj = hits[0].object;
        const pName = hitObj.name || hitObj.parent?.name;
        if (pName) setSelectedPart(pName);
      }
    };
    renderer.domElement.addEventListener('pointerdown', handlePointerDown);

    let animId = 0;
    const animate = () => {
      animId = requestAnimationFrame(animate);
      controls.autoRotate = autoRotateRef.current;
      controls.autoRotateSpeed = 1.4;
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth || 640;
      const h = container.clientHeight || 500;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener('resize', handleResize);

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener('resize', handleResize);
      renderer.domElement.removeEventListener('pointerdown', handlePointerDown);
      controls.dispose();
      renderer.dispose();
    };
  }, []);

  useEffect(() => {
    if (mode !== 'walk3d' || !isPlaying || frameGroupsRef.current.length === 0) return;
    const timer = setInterval(() => {
      setActiveFrameIdx((prev) => (prev + 1) % frameGroupsRef.current.length);
    }, 125);
    return () => clearInterval(timer);
  }, [mode, isPlaying, walkResult]);

  useEffect(() => {
    if (mode !== 'walk3d') return;
    frameGroupsRef.current.forEach((grp, idx) => {
      grp.visible = idx === activeFrameIdx;
    });
  }, [activeFrameIdx, mode]);

  const disposeObject3D = (root) => {
    if (!root) return;
    root.traverse((obj) => {
      if (obj.geometry) obj.geometry.dispose?.();
      if (obj.material) {
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        mats.forEach((m) => {
          ['map', 'normalMap', 'roughnessMap', 'metalnessMap'].forEach((k) => m?.[k]?.dispose?.());
          m?.dispose?.();
        });
      }
    });
  };

  const clearModelsFromScene = () => {
    const scene = sceneRef.current;
    if (!scene) return;
    if (boxHelperRef.current) {
      scene.remove(boxHelperRef.current);
      boxHelperRef.current.dispose?.();
      boxHelperRef.current = null;
    }
    if (activeGroupRef.current) {
      scene.remove(activeGroupRef.current);
      disposeObject3D(activeGroupRef.current);
      activeGroupRef.current = null;
    }
    frameGroupsRef.current.forEach((grp) => {
      scene.remove(grp);
      disposeObject3D(grp);
    });
    frameGroupsRef.current = [];
  };

  const loadGlbIntoScene = (glbUrl, highlightPart = '') => {
    const loader = new GLTFLoader();
    return new Promise((resolve, reject) => {
      loader.load(
        `${BACKEND_URL}${glbUrl}&t=${Date.now()}`,
        (gltf) => {
          gltf.scene.traverse((obj) => {
            if (obj.isMesh && obj.geometry) {
              obj.geometry = toCreasedNormals(obj.geometry, Math.PI / 6);
            }
          });
          applyDebugViewAndHighlight(gltf.scene, highlightPart, debugViewRef.current);
          resolve(gltf.scene);
        },
        undefined,
        (err) => reject(err)
      );
    });
  };

  const syncSlidersFromPart = (pObj) => {
    if (!pObj) return;
    setSelectedMaterial(pObj.material);
    setRoughnessVal(pObj.roughness ?? 0.65);
    setMetallicVal(pObj.metallic ?? 0.0);
    setBumpScale(pObj.bump_scale ?? 0.30);
    setColorEdit(pObj.color_edit ? { ...DEFAULT_COLOR_EDIT, ...pObj.color_edit } : { ...DEFAULT_COLOR_EDIT });
  };

  const applyPropResult = async (data, pushUndo = false) => {
    const token = ++loadTokenRef.current;
    if (pushUndo && propAsset) {
      setUndoStack((prev) => [...prev.slice(-9), propAsset]);
    }
    setPropAsset(data);
    setWeightsMode(data.weights || 'fallback');
    let nextPart = selectedPart;
    if (data.parts && data.parts.length > 0) {
      const hasCurrent = data.parts.some((p) => p.part === selectedPart);
      nextPart = hasCurrent ? selectedPart : data.parts[0].part;
      setSelectedPart(nextPart);
      syncSlidersFromPart(data.parts.find((p) => p.part === nextPart));
    }
    const loaded = await loadGlbIntoScene(data.glb_url, nextPart);
    if (token !== loadTokenRef.current) {
      disposeObject3D(loaded);
      return;
    }
    clearModelsFromScene();
    sceneRef.current?.add(loaded);
    activeGroupRef.current = loaded;
    applyDebugViewAndHighlight(loaded, nextPart, debugViewRef.current);
  };

  const handleBuildPreset = async (tplName = selectedTemplate) => {
    setLoading(true);
    setError('');
    setParsedChips(null);
    try {
      const data = await build3DProp({ template: tplName, seed, antiRepeatBlend });
      setSelectedTemplate(data.template);
      await applyPropResult(data, false);
    } catch (err) {
      setError(err.message || 'Failed to build 3D prop.');
    } finally {
      setLoading(false);
    }
  };

  const handlePromptGenerate = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError('');
    try {
      const data = await generate3DProp({ prompt, template: 'auto', seed, antiRepeatBlend });
      setSelectedTemplate(data.template);
      setParsedChips(data.parsed || null);
      if (data.parsed?.color_edit) {
        setColorEdit({ ...DEFAULT_COLOR_EDIT, ...data.parsed.color_edit });
      } else {
        setColorEdit({ ...DEFAULT_COLOR_EDIT });
      }
      await applyPropResult(data, false);
    } catch (err) {
      setError(err.message || 'Failed to generate 3D prop.');
    } finally {
      setLoading(false);
    }
  };

  const hasColorEdits = (ce) =>
    Math.abs((ce.hue_shift || 0)) > 0.5 ||
    Math.abs((ce.saturation ?? 1) - 1) > 0.01 ||
    Math.abs((ce.brightness ?? 1) - 1) > 0.01 ||
    Math.abs((ce.contrast ?? 1) - 1) > 0.01 ||
    (ce.tint_strength || 0) > 0.01 ||
    (ce.colorize_strength || 0) > 0.01;

  const handleTexturePart = async (customSeed = null, overrideEdit = null, overrideMat = null) => {
    if (!propAsset || !selectedPart) return;
    setPartLoading(true);
    setError('');
    const ce = overrideEdit !== null ? overrideEdit : colorEdit;
    try {
      const data = await texture3DPart({
        assetId: propAsset.asset_id,
        part: selectedPart,
        material: overrideMat || selectedMaterial,
        seed: customSeed,
        antiRepeatBlend,
        colorEdit: hasColorEdits(ce) ? ce : null,
        roughness: roughnessVal,
        metallic: metallicVal,
        bumpScale,
      });
      await applyPropResult(data, true);
    } catch (err) {
      setError(err.message || 'Failed to texture part.');
    } finally {
      setPartLoading(false);
    }
  };

  const handleApplyToAll = async () => {
    if (!propAsset) return;
    setPartLoading(true);
    setError('');
    try {
      const assignments = {};
      propAsset.parts.forEach((p) => {
        assignments[p.part] = lockedParts[p.part] ? p.material : selectedMaterial;
      });
      const data = await build3DProp({
        template: propAsset.template,
        assignments,
        seed,
        antiRepeatBlend,
        colorEdit: hasColorEdits(colorEdit) ? colorEdit : null,
      });
      await applyPropResult(data, true);
    } catch (err) {
      setError(err.message || 'Failed to apply material to all parts.');
    } finally {
      setPartLoading(false);
    }
  };

  const handleUndo = async () => {
    if (undoStack.length === 0) return;
    const prev = undoStack[undoStack.length - 1];
    setUndoStack((s) => s.slice(0, -1));
    await applyPropResult(prev, false);
  };

  const handleGenerateWalk3D = async () => {
    setLoading(true);
    setError('');
    try {
      const fullUrl = selectedCharUrl.startsWith('http') ? selectedCharUrl : `${BACKEND_URL}${selectedCharUrl}`;
      const blob = await (await fetch(fullUrl)).blob();
      const refB64 = await new Promise((resolve) => {
        const reader = new FileReader();
        reader.onloadend = () => resolve(reader.result);
        reader.readAsDataURL(blob);
      });
      const data = await generate3DWalkCycle({ referenceB64: refB64, seed: walkSeed, steps: 50 });
      const token = ++loadTokenRef.current;
      setWalkResult(data);
      const loadedFrames = await Promise.all(data.frames.map((f) => loadGlbIntoScene(f.glb_url)));
      if (token !== loadTokenRef.current) {
        loadedFrames.forEach(disposeObject3D);
        return;
      }
      clearModelsFromScene();
      loadedFrames.forEach((grp, idx) => {
        grp.visible = idx === 0;
        sceneRef.current?.add(grp);
      });
      frameGroupsRef.current = loadedFrames;
      setActiveFrameIdx(0);
      setIsPlaying(true);
    } catch (err) {
      setError(err.message || 'Failed to generate 3D walk cycle.');
    } finally {
      setLoading(false);
    }
  };

  const setCameraPreset = (preset) => {
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    if (!cam || !ctrl) return;
    if (preset === 'front') cam.position.set(0, 0.25, 2.2);
    else if (preset === 'side') cam.position.set(2.2, 0.25, 0);
    else if (preset === 'top') cam.position.set(0, 2.4, 0.01);
    else cam.position.set(1.35, 0.85, 1.85);
    ctrl.target.set(0, 0, 0);
    ctrl.update();
  };

  const activePartData = propAsset?.parts?.find((p) => p.part === selectedPart);

  return (
    <div className="page-container">
      <div className="page-header">
        <div>
          <h1>🧊 3D Asset Studio</h1>
          <p className="page-subtitle">
            Describe a 3D game prop or pick a template, then click any part to apply AI-generated materials.
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
          <span
            style={{
              fontSize: 11,
              fontWeight: 700,
              padding: '4px 10px',
              borderRadius: 99,
              background: weightsMode === 'trained' ? 'rgba(16, 185, 129, 0.2)' : 'rgba(245, 158, 11, 0.2)',
              color: weightsMode === 'trained' ? '#34d399' : '#fbbf24',
              border: `1px solid ${weightsMode === 'trained' ? '#10b981' : '#f59e0b'}`,
            }}
          >
            {weightsMode === 'trained' ? 'AI Texture Model Ready' : 'Fallback Mode'}
          </span>
          <button
            className="chip"
            onClick={() => setMode('prop')}
            style={mode === 'prop' ? { background: 'rgba(99, 102, 241, 0.25)', color: '#fff', borderColor: '#6366f1' } : {}}
          >
            ⚔️ 3D Props
          </button>
          <button
            className="chip"
            onClick={() => setMode('walk3d')}
            style={mode === 'walk3d' ? { background: 'rgba(99, 102, 241, 0.25)', color: '#fff', borderColor: '#6366f1' } : {}}
          >
            🏃 3D Walk Cycle
          </button>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '380px 1fr', gap: '1.15rem', alignItems: 'start' }}>
        {/* Left Controls */}
        <div className="card" style={{ padding: '1rem', display: 'flex', flexDirection: 'column', gap: '0.75rem', maxHeight: '85vh', overflowY: 'auto' }}>
          {mode === 'prop' ? (
            <>
              <form onSubmit={handlePromptGenerate} style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                <label style={{ fontSize: 12, fontWeight: 600, color: '#cbd5e1' }}>Describe Your 3D Prop</label>
                <div style={{ display: 'flex', gap: 6 }}>
                  <input
                    type="text"
                    value={prompt}
                    onChange={(e) => setPrompt(e.target.value)}
                    placeholder="e.g. wooden ak47, golden shield, steel sword"
                    style={{ flex: 1, minWidth: 0, padding: '0.45rem 0.65rem', borderRadius: 6, background: '#0f172a', color: '#f8fafc', border: '1px solid #334155', fontSize: 12 }}
                  />
                  <button type="submit" className="btn-primary" disabled={loading} style={{ padding: '0.45rem 0.85rem', fontSize: 12 }}>
                    {loading ? '...' : 'Build'}
                  </button>
                </div>
                {parsedChips && (
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', fontSize: 11 }}>
                    <span className="chip" style={{ padding: '2px 8px' }}>Prop: <strong>{parsedChips.template}</strong></span>
                    <span className="chip" style={{ padding: '2px 8px' }}>Material: <strong>{parsedChips.primary_material}</strong></span>
                    {parsedChips.color_name && (
                      <span className="chip" style={{ padding: '2px 8px' }}>Colour: <strong>{parsedChips.color_name}</strong></span>
                    )}
                  </div>
                )}
              </form>

              <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                <label style={{ fontSize: 11, fontWeight: 600, color: '#94a3b8' }}>Or Choose a 3D Template</label>
                <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                  <select
                    value={selectedTemplate}
                    onChange={(e) => {
                      setSelectedTemplate(e.target.value);
                      handleBuildPreset(e.target.value);
                    }}
                    style={{ flex: 1, padding: '0.45rem', borderRadius: 6, background: '#0f172a', color: '#f8fafc', border: '1px solid #334155', fontSize: 12 }}
                  >
                    {Object.entries(templates).map(([tid, meta]) => (
                      <option key={tid} value={tid}>{meta.name}</option>
                    ))}
                  </select>
                  <button type="button" className="chip" onClick={() => handleBuildPreset(selectedTemplate)} disabled={loading}>
                    Load
                  </button>
                </div>
              </div>

              {propAsset && (
                <>
                  <div style={{ borderTop: '1px solid #1e293b', paddingTop: 8 }}>
                    <div style={{ fontSize: 12, fontWeight: 700, color: '#e2e8f0', marginBottom: 5 }}>
                      Select Part ({propAsset.parts.length}) — Click on 3D Model or Here
                    </div>
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
                      {propAsset.parts.map((p) => {
                        const isSel = p.part === selectedPart;
                        const isLocked = !!lockedParts[p.part];
                        return (
                          <button
                            key={p.part}
                            type="button"
                            className="chip"
                            onClick={() => {
                              setSelectedPart(p.part);
                              syncSlidersFromPart(p);
                            }}
                            style={isSel ? { background: 'rgba(56, 189, 248, 0.25)', color: '#fff', borderColor: '#38bdf8' } : {}}
                          >
                            {isLocked ? '🔒 ' : ''}{p.part}: <strong>{p.material}</strong>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  <div style={{ borderTop: '1px solid #1e293b', paddingTop: 8, display: 'flex', flexDirection: 'column', gap: 8 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <span style={{ fontSize: 12, fontWeight: 700, color: '#38bdf8' }}>
                        Editing: {selectedPart}
                      </span>
                      <button
                        type="button"
                        className="chip"
                        onClick={() => setLockedParts((l) => ({ ...l, [selectedPart]: !l[selectedPart] }))}
                      >
                        {lockedParts[selectedPart] ? '🔓 Unlock Part' : '🔒 Lock Part'}
                      </button>
                    </div>

                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 4 }}>
                      {materials.map((m) => {
                        const rgb = m.color ? `rgb(${m.color[0]},${m.color[1]},${m.color[2]})` : '#64748b';
                        const active = selectedMaterial === m.name;
                        return (
                          <button
                            key={m.name}
                            type="button"
                            onClick={() => {
                              setSelectedMaterial(m.name);
                              setRoughnessVal(m.default_roughness ?? 0.65);
                              setMetallicVal(m.metallic ?? 0);
                            }}
                            style={{
                              display: 'flex',
                              alignItems: 'center',
                              gap: 4,
                              padding: '4px 5px',
                              borderRadius: 5,
                              fontSize: 11,
                              cursor: 'pointer',
                              background: active ? 'rgba(99, 102, 241, 0.25)' : '#0f172a',
                              color: '#e2e8f0',
                              border: `1px solid ${active ? '#6366f1' : '#334155'}`,
                            }}
                          >
                            <span style={{ width: 9, height: 9, borderRadius: 2, background: rgb, flexShrink: 0 }} />
                            <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{m.name}</span>
                          </button>
                        );
                      })}
                    </div>

                    <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
                      {(presets[selectedMaterial] || []).slice(0, 6).map((presetSeed, idx) => (
                        <button
                          key={presetSeed}
                          type="button"
                          className="chip"
                          disabled={partLoading || !!lockedParts[selectedPart]}
                          onClick={() => handleTexturePart(presetSeed)}
                          style={activePartData?.seed_used === presetSeed ? { background: 'rgba(16, 185, 129, 0.25)', borderColor: '#10b981', color: '#fff' } : {}}
                        >
                          Style {idx + 1}
                        </button>
                      ))}
                      <button
                        type="button"
                        className="chip"
                        disabled={partLoading || !!lockedParts[selectedPart]}
                        onClick={() => handleTexturePart(Math.floor(Math.random() * 100000))}
                      >
                        🎲 Random
                      </button>
                    </div>

                    <button
                      type="button"
                      className="btn-primary"
                      disabled={partLoading || !!lockedParts[selectedPart]}
                      onClick={() => handleTexturePart(activePartData?.seed)}
                    >
                      {partLoading ? 'Applying...' : `✨ Apply Material to ${selectedPart}`}
                    </button>

                    <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                      <button type="button" className="chip" disabled={partLoading} onClick={handleApplyToAll}>
                        🎨 Apply to All Parts
                      </button>
                      <button type="button" className="chip" disabled={undoStack.length === 0} onClick={handleUndo}>
                        ↩ Undo
                      </button>
                    </div>

                    {/* Collapsible Advanced Editor (Hue, Contrast, Surface PBR) */}
                    <div style={{ borderTop: '1px solid #1e293b', paddingTop: 6 }}>
                      <button
                        type="button"
                        className="chip"
                        onClick={() => setShowAdvanced((v) => !v)}
                        style={{ width: '100%', justifyContent: 'space-between', display: 'flex', fontWeight: 600 }}
                      >
                        <span>⚙️ Advanced Editor (Hue, Contrast, PBR)</span>
                        <span>{showAdvanced ? '▲ Hide' : '▼ Open'}</span>
                      </button>

                      {showAdvanced && (
                        <div style={{ marginTop: 8, display: 'flex', flexDirection: 'column', gap: 8, padding: '0.6rem', borderRadius: 6, background: 'rgba(15, 23, 42, 0.65)', border: '1px solid #1e293b' }}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                            <label style={{ fontSize: 10, color: '#94a3b8', display: 'flex', alignItems: 'center', gap: 6 }}>
                              Seed:
                              <input
                                type="number"
                                value={seed}
                                onChange={(e) => setSeed(e.target.value)}
                                style={{ width: 72, padding: '0.25rem 0.4rem', borderRadius: 4, background: '#0f172a', color: '#f8fafc', border: '1px solid #334155', fontSize: 11 }}
                              />
                            </label>
                            <button
                              type="button"
                              className="chip"
                              style={{ padding: '2px 7px', fontSize: 10 }}
                              onClick={() => {
                                const reset = { ...DEFAULT_COLOR_EDIT };
                                setColorEdit(reset);
                                handleTexturePart(activePartData?.seed, reset);
                              }}
                            >
                              Reset Colour
                            </button>
                          </div>

                          {/* Surface PBR Sliders */}
                          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 6, fontSize: 10, color: '#94a3b8' }}>
                            <label title="Surface relief height: 0 = flat, 0.3 = subtle grain, 1.0 = deep bump">
                              Bump ({bumpScale.toFixed(2)})
                              <input type="range" min="0" max="1" step="0.05" value={bumpScale} onChange={(e) => setBumpScale(Number(e.target.value))} style={{ width: '100%' }} />
                            </label>
                            <label title="Matte vs shiny: 0.05 = mirror glossy, 0.45 = brushed metal, 0.85 = matte stone/wood">
                              Rough ({roughnessVal.toFixed(2)})
                              <input type="range" min="0.05" max="1" step="0.05" value={roughnessVal} onChange={(e) => setRoughnessVal(Number(e.target.value))} style={{ width: '100%' }} />
                            </label>
                            <label title="0 = non-metal (wood/stone/cloth), 1 = bare metal reflections">
                              Metal ({metallicVal.toFixed(1)})
                              <input type="range" min="0" max="1" step="0.1" value={metallicVal} onChange={(e) => setMetallicVal(Number(e.target.value))} style={{ width: '100%' }} />
                            </label>
                          </div>

                          {/* Colour Presets */}
                          <div style={{ display: 'flex', gap: 4, flexWrap: 'wrap' }}>
                            {Object.entries(colorPresets).map(([name, cfg]) => (
                              <button
                                key={name}
                                type="button"
                                className="chip"
                                style={{ padding: '2px 6px', fontSize: 10 }}
                                disabled={partLoading || !!lockedParts[selectedPart]}
                                onClick={() => {
                                  const next = { ...DEFAULT_COLOR_EDIT, ...cfg };
                                  setColorEdit(next);
                                  handleTexturePart(activePartData?.seed, next);
                                }}
                              >
                                {name}
                              </button>
                            ))}
                          </div>

                          {/* Hue / Sat / Bright / Contrast */}
                          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6, fontSize: 10, color: '#94a3b8' }}>
                            <label>
                              Hue ({colorEdit.hue_shift}°)
                              <input type="range" min="-180" max="180" step="5" value={colorEdit.hue_shift} onChange={(e) => setColorEdit((c) => ({ ...c, hue_shift: Number(e.target.value) }))} style={{ width: '100%' }} />
                            </label>
                            <label>
                              Sat ({colorEdit.saturation.toFixed(2)})
                              <input type="range" min="0" max="2.5" step="0.05" value={colorEdit.saturation} onChange={(e) => setColorEdit((c) => ({ ...c, saturation: Number(e.target.value) }))} style={{ width: '100%' }} />
                            </label>
                            <label>
                              Bright ({colorEdit.brightness.toFixed(2)})
                              <input type="range" min="0.2" max="2.0" step="0.05" value={colorEdit.brightness} onChange={(e) => setColorEdit((c) => ({ ...c, brightness: Number(e.target.value) }))} style={{ width: '100%' }} />
                            </label>
                            <label>
                              Contrast ({colorEdit.contrast.toFixed(2)})
                              <input type="range" min="0.2" max="2.5" step="0.05" value={colorEdit.contrast} onChange={(e) => setColorEdit((c) => ({ ...c, contrast: Number(e.target.value) }))} style={{ width: '100%' }} />
                            </label>
                          </div>

                          {/* Tint / Colorize */}
                          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, fontSize: 10, color: '#94a3b8' }}>
                            <div style={{ display: 'flex', alignItems: 'center', gap: 5, minWidth: 0 }}>
                              <span style={{ flexShrink: 0 }}>Tint:</span>
                              <input type="color" value={colorEdit.tint_hex} onChange={(e) => setColorEdit((c) => ({ ...c, tint_hex: e.target.value }))} style={{ width: 22, height: 20, padding: 0, border: 'none', flexShrink: 0 }} />
                              <input type="range" min="0" max="1" step="0.05" value={colorEdit.tint_strength} onChange={(e) => setColorEdit((c) => ({ ...c, tint_strength: Number(e.target.value) }))} style={{ flex: 1, minWidth: 0, width: '100%' }} />
                            </div>
                            <div style={{ display: 'flex', alignItems: 'center', gap: 4, minWidth: 0 }}>
                              <span style={{ flexShrink: 0 }}>Colorize:</span>
                              <input type="color" value={colorEdit.colorize_stops?.[0] || '#1f2937'} onChange={(e) => setColorEdit((c) => ({ ...c, colorize_stops: [e.target.value, c.colorize_stops?.[1] || '#ec4899', c.colorize_stops?.[2] || '#fbcfe8'] }))} style={{ width: 18, height: 20, padding: 0, border: 'none', flexShrink: 0 }} />
                              <input type="color" value={colorEdit.colorize_stops?.[1] || '#ec4899'} onChange={(e) => setColorEdit((c) => ({ ...c, colorize_stops: [c.colorize_stops?.[0] || '#1f2937', e.target.value, c.colorize_stops?.[2] || '#fbcfe8'] }))} style={{ width: 18, height: 20, padding: 0, border: 'none', flexShrink: 0 }} />
                              <input type="range" min="0" max="1" step="0.05" value={colorEdit.colorize_strength} onChange={(e) => setColorEdit((c) => ({ ...c, colorize_strength: Number(e.target.value) }))} style={{ flex: 1, minWidth: 0, width: '100%' }} />
                            </div>
                          </div>

                          <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11, color: '#94a3b8', cursor: 'pointer' }}>
                            <input type="checkbox" checked={antiRepeatBlend} onChange={(e) => setAntiRepeatBlend(e.target.checked)} />
                            Anti-repeat blend (render effect)
                          </label>

                          {activePartData && (
                            <div style={{ display: 'flex', gap: 8, alignItems: 'center', paddingTop: 4, borderTop: '1px solid #1e293b' }}>
                              <img src={activePartData.albedo_b64} alt="Albedo" style={{ width: 44, height: 44, borderRadius: 4, border: '1px solid #334155' }} />
                              <img src={activePartData.normal_b64} alt="Normal" style={{ width: 44, height: 44, borderRadius: 4, border: '1px solid #334155' }} />
                              <div style={{ fontSize: 10, color: '#94a3b8' }}>
                                <div>Metal: {activePartData.metallic} | Rough: {activePartData.roughness} | Bump: {activePartData.bump_scale}</div>
                                <div>Faces: {activePartData.face_count} | Seed: {activePartData.seed_used ?? activePartData.seed}</div>
                                <div>Score: {activePartData.candidate_score ?? '—'} {activePartData.gate_fallback ? '(fallback)' : '(gated)'}</div>
                              </div>
                            </div>
                          )}
                        </div>
                      )}
                    </div>

                    <div style={{ display: 'flex', gap: 8, marginTop: 2 }}>
                      <a className="chip" href={`${BACKEND_URL}${propAsset.glb_url}`} download style={{ textDecoration: 'none' }}>
                        ⬇ Download .GLB
                      </a>
                      <a className="chip" href={`${BACKEND_URL}${propAsset.obj_url}`} download style={{ textDecoration: 'none' }}>
                        ⬇ Download .OBJ (ZIP)
                      </a>
                    </div>
                  </div>
                </>
              )}
            </>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.9rem' }}>
              <div style={{ fontSize: 12, color: '#fbbf24', background: 'rgba(251, 191, 36, 0.1)', padding: '0.6rem', borderRadius: 6, border: '1px solid rgba(251, 191, 36, 0.3)' }}>
                Experimental Try-Out: Lifts 8 Multi-Pose Diffusion walk frames into symmetric 2.5D relief meshes.
              </div>
              <select
                value={selectedCharUrl}
                onChange={(e) => setSelectedCharUrl(e.target.value)}
                style={{ width: '100%', padding: '0.55rem', borderRadius: 6, background: '#0f172a', color: '#f8fafc', border: '1px solid #334155' }}
              >
                {FRONT_FACING_SPRITES_25.map((c) => (
                  <option key={c.id} value={c.url}>{c.label}</option>
                ))}
              </select>
              <input
                type="number"
                value={walkSeed}
                onChange={(e) => setWalkSeed(e.target.value)}
                style={{ width: '100%', padding: '0.55rem', borderRadius: 6, background: '#0f172a', color: '#f8fafc', border: '1px solid #334155' }}
              />
              <button type="button" className="btn-primary" disabled={loading} onClick={handleGenerateWalk3D}>
                {loading ? 'Building 8-Frame 3D Pack...' : '🏃 Generate 3D Walk Cycle'}
              </button>
              {walkResult && (
                <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
                  <button type="button" className="chip" onClick={() => setIsPlaying((p) => !p)}>
                    {isPlaying ? '⏸ Pause (8 FPS)' : '▶ Play (8 FPS)'}
                  </button>
                  <span style={{ fontSize: 12, color: '#94a3b8' }}>Frame {activeFrameIdx + 1} / {walkResult.frame_count}</span>
                </div>
              )}
            </div>
          )}

          {error && (
            <div style={{ padding: '0.6rem', borderRadius: 6, background: 'rgba(239, 68, 68, 0.15)', color: '#fca5a5', fontSize: 12 }}>
              {error}
            </div>
          )}
        </div>

        {/* Right Three.js Viewport */}
        <div className="card" style={{ padding: '1rem' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10, flexWrap: 'wrap', gap: 8 }}>
            <span style={{ fontSize: 13, fontWeight: 600, color: '#e2e8f0' }}>
              Interactive 3D Viewport (Click Part to Select, Drag to Orbit)
            </span>
            <div style={{ display: 'flex', gap: 6, alignItems: 'center', flexWrap: 'wrap' }}>
              {showAdvanced && (
                <select
                  aria-label="Debug View"
                  value={debugView}
                  onChange={(e) => setDebugView(e.target.value)}
                  style={{ padding: '0.35rem 0.55rem', borderRadius: 6, background: '#0f172a', color: '#f8fafc', border: '1px solid #334155', fontSize: 12 }}
                >
                  <option value="lit">View: Lit (PBR)</option>
                  <option value="albedo">View: Texture Only</option>
                  <option value="normal">View: Normal Map</option>
                  <option value="mr">View: Roughness-Metal</option>
                  <option value="wireframe">View: Wireframe</option>
                </select>
              )}
              <button type="button" className="chip" onClick={() => setCameraPreset('front')}>Front</button>
              <button type="button" className="chip" onClick={() => setCameraPreset('side')}>Side</button>
              <button type="button" className="chip" onClick={() => setCameraPreset('top')}>Top</button>
              <button type="button" className="chip" onClick={() => setAutoRotate((r) => !r)}>
                {autoRotate ? '⏸ Spin' : '🔄 Spin'}
              </button>
            </div>
          </div>
          <div
            ref={mountRef}
            style={{ width: '100%', height: 500, borderRadius: 8, overflow: 'hidden', border: '1px solid #1e293b', background: '#141821' }}
          />
          <div style={{ marginTop: 8, fontSize: 11, color: '#64748b', display: 'flex', justifyContent: 'space-between' }}>
            <span>Geometry: Parametric templates (arbitrary imported meshes not supported)</span>
            <span>Texture Sources: ambientCG (CC0) &amp; Powered by Poly Haven (CC0)</span>
          </div>
        </div>
      </div>
    </div>
  );
}
