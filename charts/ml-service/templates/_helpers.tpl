{{- define "ml-service.labels" -}}
app: ml-service
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{- define "ml-service.deployment" -}}
apiVersion: apps/v1
kind: Deployment
metadata:
  name: {{ .root.Release.Name }}-ml-service{{ if .canary }}-canary{{ end }}
  labels:
    {{- include "ml-service.labels" .root | nindent 4 }}
    track: {{ if .canary }}canary{{ else }}stable{{ end }}
spec:
  replicas: {{ .replicas }}
  selector:
    matchLabels:
      app: ml-service
      track: {{ if .canary }}canary{{ else }}stable{{ end }}
  template:
    metadata:
      labels:
        app: ml-service
        track: {{ if .canary }}canary{{ else }}stable{{ end }}
    spec:
      securityContext:
        runAsNonRoot: true
        seccompProfile:
          type: RuntimeDefault
      containers:
        - name: ml-service
          image: "{{ .root.Values.image.repository }}:{{ .tag }}"
          imagePullPolicy: {{ .root.Values.image.pullPolicy }}
          ports:
            - containerPort: {{ .root.Values.service.targetPort }}
          envFrom:
            - configMapRef:
                name: {{ .root.Release.Name }}-config
            {{- if .root.Values.apiKeysSecret }}
            - secretRef:
                name: {{ .root.Values.apiKeysSecret }}
            {{- end }}
          resources:
            {{- toYaml .root.Values.resources | nindent 12 }}
          startupProbe:
            httpGet:
              path: /health
              port: {{ .root.Values.service.targetPort }}
            failureThreshold: 30
            periodSeconds: 5
          readinessProbe:
            httpGet:
              path: /health
              port: {{ .root.Values.service.targetPort }}
            periodSeconds: 10
          livenessProbe:
            httpGet:
              path: /health
              port: {{ .root.Values.service.targetPort }}
            periodSeconds: 20
          securityContext:
            allowPrivilegeEscalation: false
            readOnlyRootFilesystem: true
            capabilities:
              drop: ["ALL"]
{{- end }}
