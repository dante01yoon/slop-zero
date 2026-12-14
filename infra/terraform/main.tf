locals {
  network_tag = "${var.vm_name}-worker"
}

resource "google_service_account" "worker" {
  account_id   = substr(replace("${var.vm_name}-sa", "_", "-"), 0, 28)
  display_name = "slop-zero Spot GPU Worker Service Account"
}

resource "google_compute_firewall" "worker_api" {
  count   = length(var.allowed_cidrs) > 0 ? 1 : 0
  name    = "${var.vm_name}-allow-api"
  network = "default"

  allow {
    protocol = "tcp"
    ports    = [tostring(var.worker_port)]
  }

  source_ranges = var.allowed_cidrs
  target_tags   = [local.network_tag]
}

resource "google_compute_instance" "spot_worker" {
  name         = var.vm_name
  machine_type = var.machine_type
  zone         = var.zone
  tags         = [local.network_tag]

  boot_disk {
    auto_delete = true
    initialize_params {
      # Deep Learning VM image includes NVIDIA drivers + Docker + nvidia-container-toolkit
      image = "projects/deeplearning-platform-release/global/images/family/common-cu124-ubuntu-2204-py310"
      size  = var.boot_disk_size_gb
      type  = "pd-balanced"
    }
  }

  network_interface {
    network = "default"
    access_config {
      # Ephemeral public IP (free when VM is stopped; auto-resolved by local MCP proxy)
    }
  }

  scheduling {
    provisioning_model          = "SPOT"
    preemptible                 = true
    automatic_restart           = false
    on_host_maintenance         = "TERMINATE"
    instance_termination_action = "STOP"
  }

  service_account {
    email  = google_service_account.worker.email
    scopes = ["cloud-platform"]
  }

  metadata = {
    install-nvidia-driver = "True"
    startup-script = templatefile("${path.module}/startup.sh.tpl", {
      repo_url              = var.repo_url
      repo_branch           = var.repo_branch
      api_key               = var.api_key
      ollama_model          = var.ollama_model
      enabled_detectors     = var.enabled_detectors
      idle_shutdown_minutes = var.idle_shutdown_minutes
      worker_port           = var.worker_port
    })
  }

  lifecycle {
    ignore_changes = [metadata["ssh-keys"]]
  }
}
