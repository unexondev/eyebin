import axios from "axios"
import { api } from "./lib/api"
import { generateUUID } from "./lib/utils"
import type { AppContext, AppActions, SensorResponse, StreamFormat } from "./lib/defs"
import { AppState } from "./lib/defs"

import { Separator } from "@/components/ui/separator"
import {
  Alert,
  AlertDescription,
  AlertTitle,
} from "@/components/ui/alert"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"

import StreamPanel from "@/components/stream-panel"
import MonitorPanel from "@/components/monitor-panel"
import SettingsPanel from "@/components/settings-panel"
import FramesPanel from "@/components/frames-panel"
import DatasetPanel from "@/components/dataset-panel"
import ModelsPanel from "@/components/models-panel"
import ScriptsPanel from "@/components/scripts-panel"

import { useEffect, useState } from "react"

import { CgSpinnerTwoAlt } from "react-icons/cg";
import { CiWarning } from "react-icons/ci";
import { IoIosNotificationsOutline } from "react-icons/io";


const LeftPanelOptions = {
	stream: 0,
	monitor: 1,
	settings: 2
}

const RightPanelOptions = {
	frames: 0,
	dataset: 1,
	models: 2,
	scripts: 3
}

// FastAPI sends `detail` as a string for HTTPException, but as a list of
// { type, loc, msg, input } objects for 422 validation errors.
function formatErrorMessage(error: unknown): string {
	if (typeof error === "string") return error;

	if (Array.isArray(error)) {
		return error
			.map(item => item?.msg ? `${item.loc?.join(".") ?? "request"}: ${item.msg}` : JSON.stringify(item))
			.join("; ");
	}

	return JSON.stringify(error) ?? "An unexpected error occured.";
}

export function App() {

	// application state	
	const [app_context, setAppContext] = useState<AppContext>({
		state: AppState.Loading,
		last_errors: [],
		last_notifications: []
	});

	function setLoading() {
		setAppContext(prev => ({
			...prev,
			state: AppState.Loading
		}))
	}

	function setReady() {
		setAppContext(prev => ({
			...prev,
			state: AppState.Ready
		}))
	}

	function setErrored() {
		setAppContext(prev => ({
			...prev,
			state: AppState.Errored
		}))
	}

	function pushError(error: unknown) {
		const id = generateUUID();
		const message = formatErrorMessage(error);

		setAppContext(prev => ({
			...prev,
			last_errors: [
				...prev.last_errors,
				{ id, message }
			],
		}));
		
		setTimeout(() => {

			setAppContext(prev => ({
				...prev,
				last_errors: prev.last_errors.filter(error => error.id !== id),
			}));

		}, 5000);
	}

	function pushNotification(message: string) {
		const id = generateUUID();

		setAppContext(prev => ({
			...prev,
			last_notifications: [
				...prev.last_notifications,
				{ id, message }
			],
		}));
		
		setTimeout(() => {

			setAppContext(prev => ({
				...prev,
				last_notifications: prev.last_notifications.filter(notification => notification.id !== id),
			}));

		}, 5000);
	}

	const appActions : AppActions = {
		setLoading,
		setReady,
		setErrored,
		pushError,
		pushNotification
	}

	// context states
	const [sensors, setSensors] = useState<SensorResponse[] | null>(null);
	const [encodableFormats, setEncodableFormats] = useState<StreamFormat[] | null>(null);

	// navigation states
	const [left_panel_selected, setLeftPanel] = useState(LeftPanelOptions.stream)
	const [right_panel_selected, setRightPanel] = useState(RightPanelOptions.frames)
	const [dataset_for_training, setDatasetForTraining] = useState<string | null>(null)

	function handleTrainDataset(datasetId: string) {
		setDatasetForTraining(datasetId)
		setRightPanel(RightPanelOptions.models)
	}

	let left_panel;
	let right_panel;

	switch (left_panel_selected) {

		case LeftPanelOptions.stream:
			left_panel = <StreamPanel appActions={appActions} sensors={sensors} loadSensors={loadSensors} encodableFormats={encodableFormats}/>
			break

		case LeftPanelOptions.monitor:
			left_panel = <MonitorPanel appActions={appActions}/>
			break

		case LeftPanelOptions.settings:
			left_panel = <SettingsPanel/>
			break

	}

	switch (right_panel_selected) {

		case RightPanelOptions.frames:
			right_panel = <FramesPanel appActions={appActions}/>
			break

		case RightPanelOptions.dataset:
			right_panel = <DatasetPanel appActions={appActions} onTrainDataset={handleTrainDataset}/>
			break

		case RightPanelOptions.models:
			right_panel = <ModelsPanel appActions={appActions} preselectedDatasetId={dataset_for_training}/>
			break

		case RightPanelOptions.scripts:
			right_panel = <ScriptsPanel/>
			break

	}

	async function loadSensors() {

		appActions.setLoading()

		try {
			
			const res = await api.get<SensorResponse[]>("/sensor/fetch-all");
			
			setSensors(res.data);
			
		} catch (error: any) {
			
			if (axios.isAxiosError(error)) {
				appActions.pushError(
					error.response?.data?.detail ??
					"An error occured while establishing connection."
				);
			}

			else {
				appActions.pushError("An unexpected error occured.");
			}
		
		}

		finally {

			appActions.setReady();

		}

	}

	async function loadEncodableFormats() {

		appActions.setLoading()

		try {
			
			const res = await api.get<StreamFormat[]>("/stream/encodable-formats");
			
			setEncodableFormats(res.data);
			
		} catch (error: any) {
			
			if (axios.isAxiosError(error)) {
				appActions.pushError(
					error.response?.data?.detail ??
					"An error occured while establishing connection."
				);
			}

			else {
				appActions.pushError("An unexpected error occured.");
			}
		
		}

		finally {

			appActions.setReady();

		}

	}

	useEffect(() => {

		appActions.pushNotification("Welcome! We strongly recommend reading our documentation before starting.")

		loadSensors();

		loadEncodableFormats();

	}, []);

	useEffect(() => {

		if (sensors === null) return;

		appActions.pushNotification("Sensors are fetched successfully.");

	}, [sensors])

	return (
		<div className="h-screen">
			{
				app_context.state == AppState.Loading ? (
					<div className="fixed inset-0 bg-black/75 z-[9999] flex items-center justify-center">
						<CgSpinnerTwoAlt className="animate-spin" size="2.5rem"/>
					</div>
				) : (
					<div className="fixed right-4 top-4 flex flex-row gap-2 z-[9998]">
						<div className="flex flex-col gap-3">
							{
								app_context.last_errors.map(err => (

									<Alert key={err.id}
										className="border-amber-900 bg-amber-950 text-amber-50 animate-in fade-in-0 zoom-in-95 p-3 w-75">
										<CiWarning/>	
										<AlertTitle>Error</AlertTitle>
										<AlertDescription>
											{ err.message }
										</AlertDescription>
									</Alert>

								))
							}
						</div>
						<div className="flex flex-col gap-3">
							{
								app_context.last_notifications.map(err => (

									<Alert key={err.id}
										className="border-green-900 bg-green-950 text-green-50 animate-in fade-in-0 zoom-in-95 p-3 w-75">
										<IoIosNotificationsOutline/>
										<AlertTitle>Notification</AlertTitle>
										<AlertDescription>
											{ err.message }
										</AlertDescription>
									</Alert>

								))
							}
						</div>
					</div>
				)
			}
			
			<div className="flex flex-col min-w-full xl:flex-row xl:h-full">
				
				<div className="flex flex-col xl:h-screen xl:w-[50vw]">

					<ToggleGroup className="p-3 flex-0">

							<ToggleGroupItem onClick={(e) => {
								e.preventDefault();
								setLeftPanel(LeftPanelOptions.stream);
								}}>
								Stream
							</ToggleGroupItem>
					
							<ToggleGroupItem onClick={(e) => {
								e.preventDefault();
								setLeftPanel(LeftPanelOptions.monitor);
								}}>
								Monitor
							</ToggleGroupItem>

							<ToggleGroupItem onClick={(e) => {
								e.preventDefault();
								setLeftPanel(LeftPanelOptions.settings);
								}}>
								Settings
							</ToggleGroupItem>

					</ToggleGroup>

					<div className="flex-1 relative left-panel-view">
						{ left_panel }
					</div>

				</div>

				<Separator orientation="vertical" className="hidden xl:block"/>
				<Separator orientation="horizontal" className="xl:hidden"/>
					
				<div className="flex flex-col xl:h-screen xl:w-[50vw]">

					<ToggleGroup className="p-3">

							<ToggleGroupItem onClick={(e) => {
								e.preventDefault();
								setRightPanel(RightPanelOptions.frames);
								}}>
								Frames
							</ToggleGroupItem>
					
							<ToggleGroupItem onClick={(e) => {
								e.preventDefault();
								setRightPanel(RightPanelOptions.dataset);
								}}>
								Dataset
							</ToggleGroupItem>

							<ToggleGroupItem onClick={(e) => {
								e.preventDefault();
								setRightPanel(RightPanelOptions.models);
								}}>
								Models
							</ToggleGroupItem>

							<ToggleGroupItem onClick={(e) => {
								e.preventDefault();
								setRightPanel(RightPanelOptions.scripts);
								}}>
								Scripts
							</ToggleGroupItem>

					</ToggleGroup>

					<div className="flex-1 min-h-0 relative right-panel-view">
						{ right_panel }
					</div>

				</div>

			</div>

		</div>
	)
}

export default App
