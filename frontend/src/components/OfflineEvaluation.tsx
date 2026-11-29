import React from 'react';
import { Info, BarChart3 } from 'lucide-react';

export const OfflineEvaluation: React.FC = () => {
  const metrics = [
    { label: 'Accuracy', value: '50.00%', sub: 'Overall proportion of correctly classified segments' },
    { label: 'Specificity', value: '47.69%', sub: 'Proportion of non-seizure segments correctly identified' },
    { label: 'Recall', value: '51.76%', sub: 'Proportion of seizure segments detected' },
    { label: 'Precision', value: '56.41%', sub: 'Proportion of predicted seizure segments that were correct' },
    { label: 'F1 Score', value: '53.99%', sub: 'Harmonic mean of precision and recall' },
  ];

  return (
    <section id="offline-evaluation" className="py-20 bg-slate-100/50 border-t border-slate-200/80">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">

        {/* Header */}
        <div className="max-w-2xl mb-10">
          <p className="text-xs font-mono font-semibold tracking-wider text-sky-600 uppercase mb-1">
            Model Validation
          </p>
          <h2 className="text-2xl sm:text-3xl font-bold text-slate-900 tracking-tight">
            Offline model validation
          </h2>
          <p className="text-sm text-slate-600 mt-2">
            Offline evaluation results for the Quantum EEG Classifier v2.1.0 on CHB-MIT multi-channel recordings (621 features, 4 qubits). These metrics describe the trained quantum model's classification performance on validated EEG segment cohorts.
          </p>
        </div>

        {/* Metric Cards Grid */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-4">
          {metrics.map((m, idx) => (
            <div
              key={idx}
              className="surface-card rounded-xl p-5 hover:border-slate-300 transition-colors"
            >
              <span className="text-xs font-medium text-slate-500 uppercase font-mono">
                {m.label}
              </span>
              <p className="text-2xl sm:text-3xl font-extrabold text-slate-900 font-mono tracking-tight mt-1">
                {m.value}
              </p>
              <p className="text-[11px] text-slate-500 mt-1">
                {m.sub}
              </p>
            </div>
          ))}
        </div>

        {/* Scientific Honesty Disclaimer Note */}
        <div className="mt-6 flex items-start gap-3 p-4 rounded-xl bg-white border border-slate-200/80 text-xs text-slate-600">
          <Info className="w-4 h-4 text-sky-600 shrink-0 mt-0.5" />
          <p className="leading-relaxed">
            <strong>Scientific Integrity Note:</strong> Metrics shown here reflect the Quantum EEG Classifier v2.1.0 evaluated on 621-feature multi-channel EEG segments across CHB-MIT recordings using the 4-qubit Variational Quantum Circuit (ZZFeatureMap + RealAmplitudes ansatz, 256 shots). The v2.1.0 model achieves balanced sensitivity (Recall: 51.76%, Precision: 56.41%, F1 Score: 53.99%) across patient cohorts.
          </p>
        </div>

      </div>
    </section>
  );
};
