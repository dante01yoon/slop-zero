variable "aws_region" {
  description = "AWS region (e.g. us-east-1, us-west-2)"
  type        = string
  default     = "us-east-1"
}

variable "instance_name" {
  description = "EC2 Name tag"
  type        = string
  default     = "slop-zero-gpu"
}

variable "instance_type" {
  description = "GPU instance type (g6.xlarge = NVIDIA L4 24GB, g5.xlarge = NVIDIA A10G 24GB)"
  type        = string
  default     = "g6.xlarge"
}

variable "use_spot" {
  description = "Launch as an EC2 Spot instance (stop/start persistent Spot)"
  type        = bool
  default     = true
}

variable "root_volume_gb" {
  description = "EBS gp3 root disk size in GB for Docker images and cached models"
  type        = number
  default     = 80
}

variable "repo_url" {
  description = "Git repository URL for slop-zero"
  type        = string
  default     = "https://github.com/dante01yoon/slop-zero.git"
}

variable "repo_branch" {
  description = "Git branch to deploy"
  type        = string
  default     = "main"
}

variable "api_key" {
  description = "Bearer token required by the worker HTTP API"
  type        = string
  sensitive   = true
}

variable "ollama_model" {
  description = "Default Ollama model pre-cached on EBS disk"
  type        = string
  default     = "gemma3:12b"
}

variable "enabled_detectors" {
  description = "Comma-separated enabled detectors"
  type        = string
  default     = "slop_heuristics,desklib_deberta,roberta_detector,aigc_detector_zh,fast_detectgpt"
}

variable "idle_shutdown_minutes" {
  description = "Minutes of inactivity before EC2 powers itself off"
  type        = number
  default     = 10
}

variable "worker_port" {
  description = "TCP port exposed by the FastAPI worker"
  type        = number
  default     = 8765
}

variable "allowed_cidrs" {
  description = "CIDR blocks allowed to reach worker_port (e.g. [\"YOUR_IP/32\"])"
  type        = list(string)
  default     = []
}
