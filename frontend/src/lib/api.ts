import axios from "axios";

export const api = axios.create({
    baseURL: "/api",
    headers: {
        "Content-Type": "application/json",
    },
});

export function getBackendWsUrl(path: string): string {
    const cleanPath = path.startsWith("/") ? path : `/${path}`;
    const host =
        window.location.port === "5173"
            ? `${window.location.hostname}:8000`
            : window.location.host;
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${protocol}//${host}/api${cleanPath}`;
}
