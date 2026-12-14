data "aws_ami" "deep_learning_ubuntu" {
  most_recent = true
  owners      = ["amazon"]

  filter {
    name   = "name"
    values = ["Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) *"]
  }

  filter {
    name   = "architecture"
    values = ["x86_64"]
  }
}

resource "aws_security_group" "worker" {
  name        = "${var.instance_name}-sg"
  description = "Allow restricted access to slop-zero worker API"

  dynamic "ingress" {
    for_each = length(var.allowed_cidrs) > 0 ? [1] : []
    content {
      from_port   = var.worker_port
      to_port     = var.worker_port
      protocol    = "tcp"
      cidr_blocks = var.allowed_cidrs
    }
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_instance" "worker" {
  ami                    = data.aws_ami.deep_learning_ubuntu.id
  instance_type          = var.instance_type
  vpc_security_group_ids = [aws_security_group.worker.id]

  dynamic "instance_market_options" {
    for_each = var.use_spot ? [1] : []
    content {
      market_type = "spot"
      spot_options {
        instance_interruption_behavior = "stop"
        spot_instance_type             = "persistent"
      }
    }
  }

  root_block_device {
    volume_size = var.root_volume_gb
    volume_type = "gp3"
  }

  user_data = templatefile("${path.module}/../terraform/startup.sh.tpl", {
    repo_url              = var.repo_url
    repo_branch           = var.repo_branch
    api_key               = var.api_key
    ollama_model          = var.ollama_model
    enabled_detectors     = var.enabled_detectors
    idle_shutdown_minutes = var.idle_shutdown_minutes
    worker_port           = var.worker_port
  })

  tags = {
    Name = var.instance_name
  }
}
