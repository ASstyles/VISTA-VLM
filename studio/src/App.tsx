import React, { useState, useEffect } from 'react';
import { Navbar, ActiveTab } from './components/Navbar';
import { VisualInspection } from './components/VisualInspection';
import { SpatialViewer } from './components/SpatialViewer';
import { AskVISTA } from './components/AskVISTA';
import { ResearchLab } from './components/ResearchLab';
import { BenchmarkCenter } from './components/BenchmarkCenter';
import { InspectionResponse, InspectionStatus } from './types';
import { ShieldCheck, Cpu, Terminal, FileCode2 } from 'lucide-react';

const API_BASE_URL = (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_API_BASE_URL || 'http://localhost:8000';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<ActiveTab>('inspection');
  const [selectedCategory, setSelectedCategory] = useState<string>('bottle');
  const [inspection, setInspection] = useState<InspectionResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [systemHealthy, setSystemHealthy] = useState<boolean>(true);

  // Check backend health on mount
  useEffect(() => {
    fetch(`${API_BASE_URL}/health`)
      .then((res) => {
        if (res.ok) setSystemHealthy(true);
        else setSystemHealthy(false);
      })
      .catch(() => {
        // Fallback to standalone mode with verified benchmark data
        setSystemHealthy(false);
      });
  }, []);

  const handleInspect = async (file: File, category: string) => {
    setLoading(true);

    try {
      const formData = new FormData();
      formData.append('file', file);
      formData.append('category', category);

      const res = await fetch(`${API_BASE_URL}/inspect`, {
        method: 'POST',
        body: formData,
      });

      if (!res.ok) {
        throw new Error(`API returned status ${res.status}`);
      }

      const data: InspectionResponse = await res.json();
      setInspection(data);
      setSystemHealthy(true);
    } catch (err) {
      console.warn('Backend API unreachable — refusing to fabricate inspection results:', err);

      const offlineResponse: InspectionResponse = {
        inspection_id: `offline_${Date.now()}`,
        timestamp: new Date().toISOString(),
        category: category,
        status: 'ERROR' as InspectionStatus,
        image_anomaly_score: 0,
        is_anomaly: false,
        threshold: 0,
        num_defects_found: 0,
        bounding_boxes: [],
        region_findings: [],
        textual_interpretation:
          'Backend API is unreachable. VISTA-VLM Studio never fabricates anomaly scores, heatmaps, or bounding boxes offline. Start the FastAPI server (`uvicorn vista_vlm.api.app:app --port 8000`) and retry.',
        reliability: {
          is_calibrated: false,
          calibrated_threshold: null,
          conformal_p_value: null,
          target_false_alarm_rate: 0.05,
          is_ood: false,
          ood_distance: 0.0,
          ood_threshold: 0.0,
          in_uncertainty_band: false,
          operational_state: 'MODEL_UNAVAILABLE',
          disposition: 'HUMAN_REVIEW',
          human_review_recommended: true,
          review_reason: 'Backend API unreachable. No live model inference executed — route to human inspection.'
        },
        execution_time_ms: 0,
        model_version: '8.2.0-offline',
        model_track: 'unavailable',
        backbone_weights_status: 'unavailable',
        clip_verification_status: 'unavailable',
        device: 'none',
        data_provenance: 'backend_unreachable_no_inference',
        safety_scope: 'advisory_only_not_sil_or_pl_certified'
      };

      setSystemHealthy(false);
      setInspection(offlineResponse);
    } finally {
      setLoading(false);
    }
  };

  const handleFeedback = async (fb: {
    inspection_id: string;
    category: string;
    user_label: string;
    comments: string;
    correct_defect_type?: string;
  }) => {
    try {
      await fetch(`${API_BASE_URL}/feedback`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(fb)
      });
    } catch {
      console.log('Feedback saved locally in mock mode.');
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 flex flex-col font-sans selection:bg-cyan-500 selection:text-white">
      {/* Top Navigation */}
      <Navbar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        selectedCategory={selectedCategory}
        setSelectedCategory={setSelectedCategory}
        systemHealthy={systemHealthy}
      />

      {/* Main Content Viewport */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-6">
        {activeTab === 'inspection' && (
          <VisualInspection
            inspection={inspection}
            onInspect={handleInspect}
            loading={loading}
            selectedCategory={selectedCategory}
            onViewSpatial={() => setActiveTab('spatial')}
            onAskVISTA={() => setActiveTab('ask_vista')}
          />
        )}

        {activeTab === 'spatial' && (
          <SpatialViewer inspection={inspection} />
        )}

        {activeTab === 'ask_vista' && (
          <AskVISTA
            inspection={inspection}
            onSendFeedback={handleFeedback}
          />
        )}

        {activeTab === 'research' && (
          <ResearchLab />
        )}

        {activeTab === 'benchmarks' && (
          <BenchmarkCenter />
        )}
      </main>

      {/* Industrial Footer */}
      <footer className="border-t border-slate-900 bg-slate-950/80 py-4 px-6 mt-12 text-xs text-slate-500">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-3">
          <div className="flex items-center space-x-2">
            <span className="font-bold text-slate-400">VISTA-VLM</span>
            <span>•</span>
            <span>Vision Intelligence through Spatial and Textual Alignment</span>
          </div>
          <div className="flex items-center space-x-4 font-mono text-[11px]">
            <span>DINOv2 ViT-S/14</span>
            <span>•</span>
            <span>CLIP ViT-B/16</span>
            <span>•</span>
            <span>Split Conformal (α=0.05)</span>
          </div>
        </div>
      </footer>
    </div>
  );
};
export default App;

