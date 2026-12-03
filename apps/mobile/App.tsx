import { Button, Host } from "@expo/ui";
import { Asset } from "expo-asset";
import {
  RecordingPresets,
  requestRecordingPermissionsAsync,
  setAudioModeAsync,
  useAudioRecorder,
} from "expo-audio";
import { getDocumentAsync } from "expo-document-picker";
import { File, Paths } from "expo-file-system";
import { StatusBar } from "expo-status-bar";
import { useEffect, useRef, useState } from "react";
import { ActivityIndicator, ScrollView, StyleSheet, Text, View } from "react-native";
import { SafeAreaProvider, SafeAreaView } from "react-native-safe-area-context";
import { WebView } from "react-native-webview";
import type { WebViewMessageEvent } from "react-native-webview";
import engineDocument from "./src/engine-document";

const RECORD_SECONDS = 10;
const MAX_AUDIO_BYTES = 20 * 1024 * 1024;
const TRANSFER_CHARS = 128 * 1024;
const engineSource = { html: engineDocument };
const recordingIndex = require("./assets/recording-index.bin");

type Result = {
  seconds: number;
  tokens: number;
  match: { title: string; seconds: number } | null;
};

type EngineMessage =
  | { type: "boot" }
  | { type: "ready"; recordings: number }
  | { type: "result"; result: Result }
  | { type: "error"; message: string };

function RecordingScreen() {
  const engine = useRef<WebView<unknown>>(null);
  const timeout = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const recorder = useAudioRecorder(RecordingPresets.HIGH_QUALITY);
  const [recordings, setRecordings] = useState(0);
  const [status, setStatus] = useState("Loading the recording index…");
  const [working, setWorking] = useState(false);
  const [result, setResult] = useState<Result | null>(null);

  useEffect(() => () => clearTimeout(timeout.current), []);

  function showError(error: unknown) {
    clearTimeout(timeout.current);
    setWorking(false);
    setStatus(error instanceof Error ? error.message : "Could not analyze the audio.");
  }

  function awaitEngine() {
    clearTimeout(timeout.current);
    timeout.current = setTimeout(() => {
      setRecordings(0);
      showError(new Error("The audio engine did not respond. Please reopen the app."));
    }, 30_000);
  }

  async function sendFile(file: File, kind: "index" | "audio") {
    const size = file.size;
    if (!size) throw new Error("The file is empty or cannot be read.");
    if (kind === "audio" && size > MAX_AUDIO_BYTES) {
      throw new Error("Choose a file up to 20 MB.");
    }
    const data = await file.base64();
    const view = engine.current;
    if (!view) throw new Error("The audio engine is unavailable.");
    awaitEngine();
    view.injectJavaScript(`window.dspBegin("${kind}", ${size}); true;`);
    for (let offset = 0; offset < data.length; offset += TRANSFER_CHARS) {
      const chunk = data.slice(offset, offset + TRANSFER_CHARS);
      view.injectJavaScript(`window.dspAppend(${JSON.stringify(chunk)}); true;`);
    }
    view.injectJavaScript("window.dspFinish(); true;");
  }

  async function engineMessage(event: WebViewMessageEvent) {
    try {
      const message = JSON.parse(event.nativeEvent.data) as EngineMessage;
      if (message.type === "boot") {
        setRecordings(0);
        setStatus("Loading the recording index…");
        const [asset] = await Asset.loadAsync(recordingIndex);
        if (!asset.localUri) throw new Error("The offline recording index is unavailable.");
        await sendFile(new File(asset.localUri), "index");
      } else if (message.type === "ready") {
        clearTimeout(timeout.current);
        setRecordings(message.recordings);
        setStatus("Ready");
        setWorking(false);
      } else if (message.type === "result") {
        clearTimeout(timeout.current);
        setResult(message.result);
        setStatus("Ready");
        setWorking(false);
      } else if (message.type === "error") {
        showError(new Error(message.message));
      }
    } catch (error) {
      showError(error);
    }
  }

  async function analyze(uri: string) {
    const file = new File(uri);
    setResult(null);
    setStatus("Analyzing audio…");
    try {
      await sendFile(file, "audio");
    } finally {
      if (uri.startsWith(Paths.cache.uri) && file.exists) file.delete();
    }
  }

  async function chooseAudio() {
    setWorking(true);
    setStatus("Choose an audio file…");
    try {
      const selection = await getDocumentAsync({ type: "audio/*", copyToCacheDirectory: true });
      if (selection.canceled) {
        setWorking(false);
        setStatus("Ready");
        return;
      }
      await analyze(selection.assets[0].uri);
    } catch (error) {
      showError(error);
    }
  }

  async function recordAudio() {
    setWorking(true);
    setStatus("Waiting for microphone access…");
    try {
      const permission = await requestRecordingPermissionsAsync();
      if (!permission.granted) throw new Error("Allow microphone access to record audio.");
      await setAudioModeAsync({ allowsRecording: true });
      try {
        await recorder.prepareToRecordAsync();
        recorder.record({ forDuration: RECORD_SECONDS });
        setStatus(`Recording for ${RECORD_SECONDS} seconds…`);
        await new Promise<void>(resolve => setTimeout(resolve, RECORD_SECONDS * 1000 + 200));
        if (recorder.isRecording) await recorder.stop();
      } finally {
        await setAudioModeAsync({ allowsRecording: false });
      }
      if (!recorder.uri) throw new Error("The microphone did not produce an audio clip.");
      await analyze(recorder.uri);
    } catch (error) {
      showError(error);
    }
  }

  const disabled = recordings === 0 || working;
  const offset = result?.match ? Math.max(0, result.match.seconds) : null;

  return (
    <SafeAreaView style={styles.screen}>
      <StatusBar style="dark" />
      <ScrollView contentContainerStyle={styles.content}>
        <Text style={styles.kicker}>DSP501</Text>
        <Text accessibilityRole="header" style={styles.title}>Music Recognition</Text>
        <Text style={styles.description}>
          {recordings ? `${recordings} indexed recordings · ` : ""}On-device recognition
        </Text>

        <View style={styles.section}>
          <Text accessibilityRole="header" style={styles.heading}>Audio input</Text>
          <Text style={styles.description}>Choose a clip or record 10 seconds of music.</Text>
          <View style={styles.actions}>
            <Host matchContents>
              <Button label="Choose audio file" onPress={chooseAudio} disabled={disabled} />
            </Host>
            <Host matchContents>
              <Button label="Record audio" variant="outlined" onPress={recordAudio} disabled={disabled} />
            </Host>
          </View>
          <View style={styles.status}>
            {working && <ActivityIndicator />}
            <Text accessibilityLiveRegion="polite" style={styles.description}>{status}</Text>
          </View>
        </View>

        {result && (
          <View style={styles.section}>
            <Text accessibilityRole="header" style={styles.heading}>Identification result</Text>
            <Text selectable style={styles.match}>{result.match?.title ?? "No reliable match"}</Text>
            <Text style={styles.description}>
              {result.seconds.toFixed(2)} s analyzed · {result.tokens.toLocaleString()} spectral peak pairs
            </Text>
            {offset !== null && <Text style={styles.description}>Estimated start {offset.toFixed(2)} s</Text>}
          </View>
        )}
      </ScrollView>
      <View style={styles.engine} accessibilityElementsHidden importantForAccessibility="no-hide-descendants">
        <WebView<unknown>
          ref={engine}
          source={engineSource}
          originWhitelist={["*"]}
          onShouldStartLoadWithRequest={request => !request.url || request.url === "about:blank"}
          onLoadStart={awaitEngine}
          onMessage={engineMessage}
          onError={() => {
            setRecordings(0);
            showError(new Error("Could not start the local audio engine."));
          }}
        />
      </View>
    </SafeAreaView>
  );
}

export default function App() {
  return <SafeAreaProvider><RecordingScreen /></SafeAreaProvider>;
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: "#f4f7f6" },
  content: { alignSelf: "center", width: "100%", maxWidth: 620, padding: 24, gap: 14 },
  kicker: { color: "#08766c", fontSize: 12, fontWeight: "700", letterSpacing: 1.8 },
  title: { fontSize: 36, lineHeight: 40, fontWeight: "700", color: "#152b31" },
  description: { color: "#43575c", fontSize: 15, lineHeight: 22, flexShrink: 1 },
  section: { gap: 10, backgroundColor: "#fff", borderColor: "#d9e3e1", borderWidth: 1,
    borderRadius: 14, padding: 16, marginTop: 8 },
  heading: { color: "#152b31", fontSize: 19, fontWeight: "700" },
  actions: { alignItems: "flex-start", gap: 8 },
  status: { minHeight: 26, flexDirection: "row", alignItems: "center", gap: 8 },
  match: { color: "#142d32", fontSize: 22, fontWeight: "700" },
  engine: { position: "absolute", width: 1, height: 1, opacity: 0 },
});
