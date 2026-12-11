# Architecture

## MLOps Pipeline

```
┌──────────────────────────────────────────────────────────────┐
│                      MLOps Lifecycle                           │
│                                                                │
│  Train                    Register              Serve          │
│  ┌────────────┐          ┌──────────┐         ┌──────────┐   │
│  │ Argo       │  MLflow  │ Model    │  Deploy │ Flask +  │   │
│  │ Workflow   │────────→│ Registry │────────→│ Gunicorn │   │
│  │ (DAG)     │  track   │ (S3)     │  alias  │ (A/B)    │   │
│  └────────────┘          └──────────┘         └────┬─────┘   │
│       │                                             │          │
│  Validate → Train → Test → Register          Predict API     │
│                                                     │          │
│                                            ┌────────▼───────┐│
│                                            │   Prometheus    ││
│                                            │   (latency,    ││
│                                            │    drift,      ││
│                                            │    errors)     ││
│                                            └────────────────┘│
└──────────────────────────────────────────────────────────────┘
```

## Training Pipeline (Argo Workflows)

```
validate-data ──→ train-model ──→ test-model ──→ register-model
     │                 │               │               │
  Check shape    3 hyperparams    pytest suite    Promote to
  and classes    MLflow tracking   accuracy>90%    "champion"
```

## A/B Testing (Canary Deployment)

```
                    Incoming Request
                          │
                    ┌─────▼─────┐
                    │  Router   │
                    │ (random%) │
                    └─────┬─────┘
              ┌───────────┼───────────┐
              ▼                       ▼
     ┌────────────────┐    ┌────────────────┐
     │  Champion (90%) │    │ Challenger (10%)│
     │  models:/.../   │    │  models:/.../   │
     │  @champion      │    │  @challenger    │
     └────────┬───────┘    └────────┬────────┘
              │                      │
              └──────────┬───────────┘
                         ▼
              Prometheus metrics per version
              → Compare accuracy, latency
              → Promote or rollback
```

## Model Monitoring

| Alert | Condition | Action |
|-------|-----------|--------|
| Latency High | P95 >500ms for 2m | Scale up / optimize model |
| Serving Down | Endpoint unreachable 1m | Restart / failover |
| Error Rate | >5% errors for 3m | Check model, rollback |
| Model Drift | Class distribution shift >15% | Retrain on fresh data |

## Trade-offs

| Decision | Why | Alternative |
|----------|-----|-------------|
| MLflow over W&B | Open-source, self-hosted, free | W&B — better UI, SaaS cost |
| Argo Workflows over Kubeflow | Lightweight, general-purpose | Kubeflow — more ML-specific, heavier |
| Flask serving over KServe | Simple, full control | KServe — auto-scaling, GPU, more features |
| Prometheus metrics over custom | Same stack as infra monitoring | Custom dashboard — isolated, extra cost |
| A/B via code over Istio | No service mesh dependency | Istio — L7 traffic splitting, more robust |
