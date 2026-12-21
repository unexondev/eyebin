import Dexie, { type Table } from "dexie";
import type { Point, SensorResponse } from "./defs";
import { generateUUID } from "./utils";

export interface SnapshotSensorInfo {
    device_name: string;
    device_serial_number: string;
}

export interface Snapshot {
    id: string;
    timestamp: number;
    sensor: SnapshotSensorInfo;
    image: Blob;
}

/**
 * Portable, client-side dataset container.
 * Different datasets can contain snapshots from different time windows
 * or the same snapshot annotated differently for separate backend models.
 */
export interface DatasetRecord {
    id: string;
    name: string;
    description: string;
    created_at: number;
    updated_at: number;
}

/**
 * Self-contained annotated (image, mask, points) sample stored on the frontend
 * and linked to a dataset via `dataset_id`.
 */
export interface AnnotatedSample {
    id: string;
    dataset_id: string;
    snapshot_id: string | null;
    timestamp: number;
    sensor: SnapshotSensorInfo;
    image: Blob;
    mask: Blob;
    points: Point[];
    coverage_ratio: number;
}

class SSDB extends Dexie {
    snapshots!: Table<Snapshot, string>;
    datasets!: Table<DatasetRecord, string>;
    annotations!: Table<AnnotatedSample, string>;

    constructor() {
        super("Snapshot-DB");

        this.version(1).stores({
            snapshots: "id,timestamp",
        });

        this.version(2).stores({
            snapshots: "id,timestamp",
            datasets: "id,name,created_at,updated_at",
            annotations: "id,dataset_id,snapshot_id,timestamp",
        });
    }
}

export function createSnapshot(
    image: Blob,
    sensor: SensorResponse | SnapshotSensorInfo
): Snapshot {
    return {
        id: generateUUID(),
        timestamp: Date.now(),
        sensor: {
            device_name: sensor.device_name,
            device_serial_number: sensor.device_serial_number,
        },
        image,
    };
}

export function createDataset(name: string, description = ""): DatasetRecord {
    const now = Date.now();
    return {
        id: generateUUID(),
        name: name.trim(),
        description: description.trim(),
        created_at: now,
        updated_at: now,
    };
}

export function createAnnotatedSample(params: {
    dataset_id: string;
    snapshot_id: string | null;
    sensor: SnapshotSensorInfo;
    image: Blob;
    mask: Blob;
    points: Point[];
    coverage_ratio: number;
}): AnnotatedSample {
    return {
        id: generateUUID(),
        dataset_id: params.dataset_id,
        snapshot_id: params.snapshot_id,
        timestamp: Date.now(),
        sensor: {
            device_name: params.sensor.device_name,
            device_serial_number: params.sensor.device_serial_number,
        },
        image: params.image,
        mask: params.mask,
        points: params.points.map((p) => ({
            coords: [p.coords[0], p.coords[1]],
            type: p.type,
        })),
        coverage_ratio: params.coverage_ratio,
    };
}

export async function deleteDatasetWithSamples(datasetId: string): Promise<void> {
    await ssdb.transaction("rw", ssdb.datasets, ssdb.annotations, async () => {
        await ssdb.annotations.where("dataset_id").equals(datasetId).delete();
        await ssdb.datasets.delete(datasetId);
    });
}

export function base64ToBlob(base64: string, mimeType = "image/png"): Blob {
    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
        bytes[i] = binary.charCodeAt(i);
    }
    return new Blob([bytes], { type: mimeType });
}

export const ssdb = new SSDB();

export const MAX_SNAPSHOT_COUNT = 50;
