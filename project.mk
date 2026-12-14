###############################################################################
 #
 # Copyright (C) 2024 Analog Devices, Inc.
 #
 # Licensed under the Apache License, Version 2.0 (the "License");
 # you may not use this file except in compliance with the License.
 # You may obtain a copy of the License at
 #
 #     http://www.apache.org/licenses/LICENSE-2.0
 #
 # Unless required by applicable law or agreed to in writing, software
 # distributed under the License is distributed on an "AS IS" BASIS,
 # WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 # See the License for the specific language governing permissions and
 # limitations under the License.
 #
 ##############################################################################
# Feather OV7692 camera and Arm CNN application.
PROJECT ?= human-presence
override CAMERA=OV7692
AUTOSEARCH = 0
IPATH += .
SRCS += main.c cnn_runtime.c platform_msdk.c
MXC_OPTIMIZE_CFLAGS = -O2
