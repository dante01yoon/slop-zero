variable "project_id" {
  description = "GCP Project ID where the Spot GPU VM will be created"
  type        = string
}

variable "region" {
  description = "GCP Region"
  type        = string
  default     = "us-central1"
}

variable "zone" {
  description = "GCP Zone with NVIDIA L4 Spot availability (e.g. us-central1-a, us-east1-b)"
  type        = string
  default     = "us-central1-a"
}

variable "vm_name" {
  description = "Compute Engine instance name"
  type        = string
  default     = "slop-zero-spot-l4"
}

variable "machine_type" {
  description = "Machine type (g2-standard-4 includes 1x NVIDIA L4 24GB GPU)"
  type        = string
  default     = "g2-standard-4"
}

variable "boot_disk_size_gb" {
  description = "Persistent SSD size in GB (stores Docker images + LLM + HF detector caches)"
  type        = number
  default     = 80
}

variable "repo_url" {
  description = "Git repository URL for slop-zero"
  type        = string
  default     = "https://github.com/dante01yoon/slop-zero.git"
}

variable "repo_branch" {
  description = "Git branch or tag to deploy on the VM"
  type        = string
  default     = "main"
}

variable "api_key" {
  description = "Bearer token required by the worker HTTP API"
  type        = string
  sensitive   = true
}

variable "ollama_model" {
  description = "Default Ollama model pre-cached on the VM disk"
  type        = string
  default     = "gemma3:12b"
}

variable "enabled_detectors" {
  description = "Comma-separated detectors enabled on the GPU worker"
  type        = string
  default     = "slop_heuristics,desklib_deberta,roberta_detector,aigc_detector_zh,fast_detectgpt"
}

variable "idle_shutdown_minutes" {
  description = "Minutes of inactivity before the Spot VM shuts itself down automatically"
  type        = number
  default     = 10
}

variable "worker_port" {
  description = "TCP port exposed by the FastAPI worker"
  type        = number
  default     = 8765
}

variable "allowed_cidrs" {
  description = "CIDR blocks allowed to reach worker_port (set to your IP/32 or empty list if using Tailscale)"
  type        = list(string)
  default     = []
}
