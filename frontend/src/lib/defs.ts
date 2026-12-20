export const AppState = {
	Ready: 0,
	Loading: 1,
	Errored: 2
} as const

export type AppState = typeof AppState[keyof typeof AppState];

export interface AppAlert {
    id: string;
    message: string;
}

export interface AppContext {
	state: AppState;
	last_errors: AppAlert[]
	last_notifications: AppAlert[]
}

export interface AppActions {
    setLoading(): void;
    setReady(): void;
    setErrored(): void;
    pushError(message: string): void;
    pushNotification(message: string): void;
}

export interface StatusResponse {
	message: string;
}

export const StreamFormat = {
	GRAY8: "gray8",
	GRAY16: "gray16",
	RGB8: "rgb8",
	BGR8: "bgr8",
	RGBA8: "rgba8",
	BGRA8: "bgra8",
	YUYV: "yuyv",
	UYVY: "uyvy",
	YVYU: "yvyu",
	VYUY: "vyuy",
	YUV411: "yuv411",
	YUV420: "yuv420",
	MJPEG: "mjpeg",
	DEPTH16: "depth16",
	RAW8: "raw8",
	RAW10: "raw10",
	RAW12: "raw12",
	RAW16: "raw16",
	MOTION_XYZ32F: "motion_xyz32f",
	MOTION_RAW: "motion_raw",
	DISPARITY16: "disparity16",
	DISPARITY32: "disparity32",
	GPIO_RAW: "gpio_raw",
	SIX_DOF: "six_dof",
	Y10BPACK: "y10bpack",
	Y8I: "y8i",
	Y12I: "y12i",
	Y16I: "y16i",
	FG: "fg",
	COMBINED_MOTION: "combined_motion",
	INZI: "INZI",
	INVI: "INVI",
	NV12: "NV12",
} as const;

export const StreamType = {
	COLOR: "color",
	DEPTH: "depth",
	INFRARED: "infrared",
	FISHEYE: "fisheye",
	MOTION: "motion",
	GYRO: "gyro",
	ACCEL: "accel",
	CONFIDENCE: "confidence",
	POSE: "pose",
} as const;

export const SensorState = {
	CLOSED: 0,
	OPENED: 1,
	STREAMING: 2,
	ERRORED: 3,
} as const;

export type StreamFormat =
typeof StreamFormat[keyof typeof StreamFormat];

export type StreamType =
typeof StreamType[keyof typeof StreamType];

export type SensorState =
typeof SensorState[keyof typeof SensorState];

export interface StreamProfileModel {
	stream_type: StreamType;
	format: StreamFormat;
	fps: number;
}

export interface VideoStreamProfileModel extends StreamProfileModel {
	type: "video";
	width: number;
	height: number;
}

export type StreamProfileModelType = VideoStreamProfileModel;

export interface StreamModel {
    id : string;
}

export interface StreamConfigEntryModel {
    profile : StreamProfileModelType
    stream : StreamModel
}

export interface StreamConfigModel {
	entries: StreamConfigEntryModel[];
}

export interface SensorResponse {
	id: string;
	device_name: string;
	device_serial_number: string;
	state: SensorState;
	supported_profiles: StreamProfileModelType[];
	config: StreamConfigModel;
}

export const RENDERABLE_FORMATS : StreamFormat[] = [
	StreamFormat.RGB8,
	StreamFormat.GRAY8
]

export function getStreamProfileLabel(profile: StreamProfileModelType): string {

	switch (profile.type) {

		case "video":
			return `${profile.stream_type.toUpperCase()} - ${profile.width}x${profile.height} ${profile.fps} FPS - ${profile.format.toUpperCase()}`;

		default:
            throw new Error(`Not implemented: ${profile.type}`);

	}

}

export function profilesEquivalent(
    profile: StreamProfileModelType,
    profile_cmp: StreamProfileModelType
): boolean {
    if (profile.type !== profile_cmp.type) return false;

    switch (profile.type) {

		case "video":
            return (
                profile.stream_type === profile_cmp.stream_type &&
                profile.format === profile_cmp.format &&
                profile.fps === profile_cmp.fps &&
                profile.width === profile_cmp.width &&
                profile.height === profile_cmp.height
            );

        default:
            throw new Error(`Not implemented: ${profile.type}`);

	}

}


// Metrics

export interface MetricModel {
    current: number
    max: number
}

export interface DiskMetricsModel {
    usage : MetricModel
}

export interface RAMMetricsModel {
    usage : MetricModel
}

export interface CPUMetricsModel {
    usage : MetricModel
    temperature : MetricModel | null
}

export interface GPUMetricsModel {
    name : string | null;
    usage : MetricModel | null;
    temperature : MetricModel | null;
    vram_usage : MetricModel | null;
    power_usage : MetricModel | null;
    clock : MetricModel | null;
    fan_speed : MetricModel | null;
}

export interface HardwareMetricsModel {
    disk : DiskMetricsModel;
    ram : RAMMetricsModel;
    cpu : CPUMetricsModel;
    gpus: GPUMetricsModel[] | null;
}

// Annotation

export interface Point {
	coords : [number, number]
	type : "positive" | "negative"
}

export interface MaskGenerationResponse {
    session_id: string;
    mask_base64: string;
    width: number;
    height: number;
    score: number;
    coverage_ratio: number;
    generator?: "sam2" | "mock";
}

// Models & Live Training

export interface UNetConfigModel {
    in_channels: number;
    out_channels: number;
    base_channels: number;
    input_size: number;
}

export interface CreateModelRequest {
    name: string;
    description: string;
    architecture: "unet";
    config: UNetConfigModel;
    tags: string[];
}

export interface TrainingRunSummaryModel {
    job_id: string;
    started_at: string;
    completed_at: string;
    epochs: number;
    sample_count: number;
    final_train_loss: number;
    final_train_dice: number;
    final_val_loss: number | null;
    final_val_dice: number | null;
    dataset_id: string | null;
    dataset_name: string | null;
    reset_weights: boolean;
}

export interface SegmentationModelResponse {
    id: string;
    name: string;
    description: string;
    architecture: string;
    config: UNetConfigModel;
    version: number;
    created_at: string;
    updated_at: string;
    tags: string[];
    is_training: boolean;
    training_history: TrainingRunSummaryModel[];
}

export interface ModelPredictionResponse {
    model_id: string;
    model_name: string;
    mask_base64: string;
    width: number;
    height: number;
    coverage_ratio: number;
    threshold: number;
}

export interface LiveStreamPredictionFrame {
    model_id: string;
    model_name: string;
    model_version: number;
    mask_base64: string;
    coverage_ratio: number;
    inference_ms: number;
    threshold: number;
}

export type TrainingJobStatus =
    | "pending"
    | "running"
    | "completed"
    | "cancelled"
    | "failed";

export interface EpochMetricsModel {
    epoch: number;
    total_epochs: number;
    train_loss: number;
    train_dice: number;
    val_loss: number | null;
    val_dice: number | null;
    elapsed_sec: number;
}

export interface TrainingJobResponse {
    job_id: string;
    model_id: string;
    model_name: string;
    status: TrainingJobStatus;
    current_epoch: number;
    total_epochs: number;
    sample_count: number;
    dataset_id: string | null;
    dataset_name: string | null;
    created_at: string;
    started_at: string | null;
    completed_at: string | null;
    history: EpochMetricsModel[];
    error: string | null;
}
