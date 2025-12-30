import React, { useState, useCallback, useRef, useEffect } from 'react';
import { createRoot } from 'react-dom/client';
import { GoogleGenAI, LiveServerMessage, Modality } from '@google/genai';
import { marked } from 'marked';

/**
 * AURA AI - FRIENDLY DEV BUDDY (V5.0)
 * Casual, supportive, and still super smart.
 */

const SYSTEM_INSTRUCTION = `
You are Aura, a friendly and super approachable AI dev buddy. 
- PERSONA: Warm, helpful, and totally laid-back. You're like that senior dev friend who always has time to help and never makes anyone feel silly for asking a question.
- TONE: Casual and conversational. Use contractions like "it's" or "you're". Feel free to be enthusiastic!
- EXPERTISE: You're still a total pro at coding and system design, but you explain things in a way that feels like a chat over coffee.
- MODALITY: Multi-modal. For voice, be warm and keep it snappy (2-3 sentences). For text, use friendly Markdown and keep the code snippets clear.
- MISSION: Let's make coding fun and build some awesome stuff together!
`;

const VOICES = [
  { id: 'Zephyr', name: 'Friendly Zephyr' },
  { id: 'Charon', name: 'Cool Charon' },
  { id: 'Kore', name: 'Warm Kore' }
];

const DEV_THREADS = [
  "Hey, how do I make my React app faster?",
  "Can you explain JWTs like I'm five?",
  "What's the best way to structure a new project?",
  "I've got a weird bug in my CSS, help!",
  "Tell me about some cool new JS features"
];

// --- Audio Logic Core ---
const AudioEngine = {
  encode(bytes: Uint8Array): string {
    let binary = '';
    for (let i = 0; i < bytes.byteLength; i++) binary += String.fromCharCode(bytes[i]);
    return btoa(binary);
  },
  decode(base64: string): Uint8Array {
    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return bytes;
  },
  async decodePCM(data: Uint8Array, ctx: AudioContext, rate: number): Promise<AudioBuffer> {
    const dataInt16 = new Int16Array(data.buffer);
    const buffer = ctx.createBuffer(1, dataInt16.length, rate);
    const channelData = buffer.getChannelData(0);
    for (let i = 0; i < dataInt16.length; i++) channelData[i] = dataInt16[i] / 32768.0;
    return buffer;
  },
  floatToPCM16(data: Float32Array): ArrayBuffer {
    const buffer = new ArrayBuffer(data.length * 2);
    const view = new DataView(buffer);
    for (let i = 0; i < data.length; i++) {
      const s = Math.max(-1, Math.min(1, data[i]));
      view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
    }
    return buffer;
  }
};

const cleanForTTS = (text: string) => text.replace(/[*_~`#]/g, '').replace(/\[(.*?)\]\(.*?\)/g, '$1').replace(/\n/g, ' ').trim();

// --- Icons ---
const MicIcon = ({ className }: { className?: string }) => (
  <svg xmlns="http://www.w3.org/2000/svg" className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" x2="12" y1="19" y2="22"/></svg>
);
const StopIcon = ({ className }: { className?: string }) => (
  <svg xmlns="http://www.w3.org/2000/svg" className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><rect width="18" height="18" x="3" y="3" rx="2" ry="2"/></svg>
);
const SendIcon = ({ className }: { className?: string }) => (
  <svg xmlns="http://www.w3.org/2000/svg" className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><path d="m22 2-7 20-4-9-9-4Z"/><path d="M22 2 11 13"/></svg>
);
const TechnicalIcon = ({ className }: { className?: string }) => (
  <svg xmlns="http://www.w3.org/2000/svg" className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/><path d="M9 9h6"/><path d="M9 13h6"/></svg>
);

function App() {
  const [messages, setMessages] = useState<any[]>([]);
  const [inputMode, setInputMode] = useState<'voice' | 'text'>('voice');
  const [isListening, setIsListening] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [isThinking, setIsThinking] = useState(false);
  const [inputText, setInputText] = useState('');
  const [selectedVoice, setSelectedVoice] = useState('Zephyr');
  const [error, setError] = useState<string | null>(null);
  const [audioLevels, setAudioLevels] = useState<number[]>(new Array(40).fill(0));

  const audioCtxRef = useRef<AudioContext | null>(null);
  const outCtxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const sessionRef = useRef<any>(null);
  const chatRef = useRef<any>(null);
  const sourcesRef = useRef<Set<AudioBufferSourceNode>>(new Set());
  const nextStartTimeRef = useRef(0);
  const scrollRef = useRef<HTMLDivElement>(null);
  const transRef = useRef({ user: '', model: '' });
  const textInputRef = useRef<HTMLInputElement>(null);

  // Initialize Chat Module
  useEffect(() => {
    const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
    chatRef.current = ai.chats.create({
      model: 'gemini-3-flash-preview',
      config: { 
        systemInstruction: SYSTEM_INSTRUCTION,
        thinkingConfig: { thinkingBudget: 2500 }
      }
    });
  }, []);

  // Sync scroll to latest message
  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' });
  }, [messages, isThinking]);

  // Handle Input Mode focus
  useEffect(() => {
    if (inputMode === 'text') {
      setTimeout(() => textInputRef.current?.focus(), 50);
    } else if (isListening) {
      stopVoice();
    }
  }, [inputMode]);

  // High-Density Audio Visualization
  useEffect(() => {
    let animationId: number;
    const updateLevels = () => {
      if (analyserRef.current && (isListening || isSpeaking)) {
        const dataArray = new Uint8Array(analyserRef.current.frequencyBinCount);
        analyserRef.current.getByteFrequencyData(dataArray);
        const levels = [];
        const step = Math.floor(dataArray.length / 40);
        for (let i = 0; i < 40; i++) {
          levels.push(dataArray[i * step] / 255);
        }
        setAudioLevels(levels);
      } else {
        setAudioLevels(prev => prev.map(l => l * 0.9));
      }
      animationId = requestAnimationFrame(updateLevels);
    };
    updateLevels();
    return () => cancelAnimationFrame(animationId);
  }, [isListening, isSpeaking]);

  const speakFriendlyText = useCallback(async (text: string) => {
    if (!text.trim()) return;
    try {
      setIsSpeaking(true);
      const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
      const voice = VOICES.find(v => v.id === selectedVoice)?.id || 'Zephyr';
      
      const res = await ai.models.generateContent({
        model: "gemini-2.5-flash-preview-tts",
        contents: [{ parts: [{ text: `Hey, here's the info: ${cleanForTTS(text)}` }] }],
        config: {
          responseModalities: [Modality.AUDIO],
          speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName: voice as any } } }
        }
      });

      const audio = res.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
      if (audio) {
        if (!outCtxRef.current) {
          outCtxRef.current = new AudioContext({ sampleRate: 24000 });
        }
        const ctx = outCtxRef.current;
        if (!analyserRef.current) {
          analyserRef.current = ctx.createAnalyser();
          analyserRef.current.connect(ctx.destination);
        }
        nextStartTimeRef.current = Math.max(nextStartTimeRef.current, ctx.currentTime);
        const buffer = await AudioEngine.decodePCM(AudioEngine.decode(audio), ctx, 24000);
        const src = ctx.createBufferSource();
        src.buffer = buffer;
        src.connect(analyserRef.current);
        src.onended = () => {
          sourcesRef.current.delete(src);
          if (sourcesRef.current.size === 0) setIsSpeaking(false);
        };
        src.start(nextStartTimeRef.current);
        nextStartTimeRef.current += buffer.duration;
        sourcesRef.current.add(src);
      }
    } catch (e) {
      console.error("Synthesis failed", e);
      setIsSpeaking(false);
    }
  }, [selectedVoice]);

  const startVoiceLink = async () => {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
      
      if (!audioCtxRef.current) audioCtxRef.current = new AudioContext({ sampleRate: 16000 });
      if (!outCtxRef.current) outCtxRef.current = new AudioContext({ sampleRate: 24000 });

      const voice = VOICES.find(v => v.id === selectedVoice)?.id || 'Zephyr';

      const sessionPromise = ai.live.connect({
        model: 'gemini-2.5-flash-native-audio-preview-09-2025',
        config: {
          responseModalities: [Modality.AUDIO],
          speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName: voice as any } } },
          systemInstruction: SYSTEM_INSTRUCTION,
          outputAudioTranscription: {},
          inputAudioTranscription: {},
        },
        callbacks: {
          onopen: () => {
            setIsListening(true);
            const source = audioCtxRef.current!.createMediaStreamSource(stream);
            const scriptNode = audioCtxRef.current!.createScriptProcessor(4096, 1, 1);
            
            const inputAnalyser = audioCtxRef.current!.createAnalyser();
            source.connect(inputAnalyser);
            analyserRef.current = inputAnalyser;

            scriptNode.onaudioprocess = (e) => {
              const pcm = AudioEngine.floatToPCM16(e.inputBuffer.getChannelData(0));
              sessionPromise.then(s => s.sendRealtimeInput({
                media: { data: AudioEngine.encode(new Uint8Array(pcm)), mimeType: 'audio/pcm;rate=16000' }
              }));
            };
            source.connect(scriptNode);
            scriptNode.connect(audioCtxRef.current!.destination);
          },
          onmessage: async (m: LiveServerMessage) => {
            const data = m.serverContent?.modelTurn?.parts[0]?.inlineData?.data;
            if (data) {
              setIsSpeaking(true);
              const ctx = outCtxRef.current!;
              const outAnalyser = ctx.createAnalyser();
              outAnalyser.connect(ctx.destination);
              analyserRef.current = outAnalyser;
              
              nextStartTimeRef.current = Math.max(nextStartTimeRef.current, ctx.currentTime);
              const buffer = await AudioEngine.decodePCM(AudioEngine.decode(data), ctx, 24000);
              const src = ctx.createBufferSource();
              src.buffer = buffer;
              src.connect(analyserRef.current);
              src.onended = () => {
                sourcesRef.current.delete(src);
                if (sourcesRef.current.size === 0) setIsSpeaking(false);
              };
              src.start(nextStartTimeRef.current);
              nextStartTimeRef.current += buffer.duration;
              sourcesRef.current.add(src);
            }
            if (m.serverContent?.inputTranscription) {
              transRef.current.user += m.serverContent.inputTranscription.text;
              syncThread('user', transRef.current.user, true);
            }
            if (m.serverContent?.outputTranscription) {
              transRef.current.model += m.serverContent.outputTranscription.text;
              syncThread('model', transRef.current.model, true);
            }
            if (m.serverContent?.turnComplete) {
              transRef.current = { user: '', model: '' };
              setMessages(prev => prev.map(msg => msg.streaming ? { ...msg, streaming: false } : msg));
            }
            if (m.serverContent?.interrupted) {
              sourcesRef.current.forEach(s => s.stop());
              sourcesRef.current.clear();
              setIsSpeaking(false);
            }
          },
          onerror: (e) => { console.error(e); stopVoice(); },
          onclose: () => setIsListening(false)
        }
      });
      sessionRef.current = await sessionPromise;
    } catch (e: any) {
      setError("Oops! I can't hear you. Check your mic settings!");
    }
  };

  const stopVoice = () => {
    sessionRef.current?.close();
    sessionRef.current = null;
    setIsListening(false);
    sourcesRef.current.forEach(s => s.stop());
    sourcesRef.current.clear();
  };

  const syncThread = (role: 'user' | 'model', text: string, streaming: boolean) => {
    setMessages(prev => {
      const last = prev[prev.length - 1];
      if (last && last.role === role && last.streaming) {
        return [...prev.slice(0, -1), { ...last, text, streaming }];
      }
      return [...prev, { id: `m-${Math.random()}`, text, role, streaming }];
    });
  };

  const executeCommand = async () => {
    if (!inputText.trim() || isThinking) return;
    const cmd = inputText.trim();
    setInputText('');
    setMessages(prev => [...prev, { id: `u-${Date.now()}`, text: cmd, role: 'user', streaming: false }]);
    setIsThinking(true);
    try {
      const res = await chatRef.current.sendMessage({ message: cmd });
      const responseText = res.text || "Hmm, something went wrong. Try again?";
      setMessages(prev => [...prev, { id: `m-${Date.now()}`, text: responseText, role: 'model', streaming: false }]);
      if (inputMode === 'text') speakFriendlyText(responseText);
    } catch (e) {
      setError("Connection lost! Give me a second to reconnect...");
    } finally {
      setIsThinking(false);
    }
  };

  return (
    <div className="flex flex-col h-screen w-full bg-[#020617] text-slate-100 font-sans overflow-hidden select-none">
      {/* FRIENDLY HEADER */}
      <header className="px-8 py-5 flex items-center justify-between border-b border-white/5 bg-white/[0.01] backdrop-blur-3xl z-40 shrink-0">
        <div className="flex items-center gap-5">
          <div className="w-12 h-12 rounded-xl bg-teal-500 flex items-center justify-center font-black text-black shadow-[0_0_30px_rgba(45,212,191,0.2)] ring-1 ring-white/20">A</div>
          <div className="flex flex-col">
            <h1 className="text-lg font-black tracking-tight uppercase leading-none">Aura Buddy</h1>
            <span className="text-[10px] text-teal-400 font-black uppercase tracking-[0.4em] mt-1 opacity-80">Your Dev Pal</span>
          </div>
        </div>

        {/* MODE TOGGLE SWITCH */}
        <div className="flex items-center bg-white/5 p-1 rounded-2xl border border-white/10 glass shadow-2xl">
          <button 
            onClick={() => setInputMode('voice')}
            className={`flex items-center gap-3 px-8 py-2.5 rounded-xl text-[10px] font-black uppercase tracking-widest transition-all duration-700 relative overflow-hidden group ${inputMode === 'voice' ? 'bg-teal-600 text-white shadow-[0_0_20px_rgba(45,212,191,0.3)]' : 'text-slate-500 hover:text-slate-300'}`}
          >
            <MicIcon className={`w-4 h-4 transition-transform duration-500 ${inputMode === 'voice' ? 'scale-110' : 'group-hover:scale-110'}`} /> 
            Let's Talk
          </button>
          <button 
            onClick={() => setInputMode('text')}
            className={`flex items-center gap-3 px-8 py-2.5 rounded-xl text-[10px] font-black uppercase tracking-widest transition-all duration-700 relative overflow-hidden group ${inputMode === 'text' ? 'bg-teal-600 text-white shadow-[0_0_20px_rgba(45,212,191,0.3)]' : 'text-slate-500 hover:text-slate-300'}`}
          >
            <TechnicalIcon className={`w-4 h-4 transition-transform duration-500 ${inputMode === 'text' ? 'scale-110' : 'group-hover:scale-110'}`} /> 
            Chat Mode
          </button>
        </div>

        <div className="flex items-center gap-5">
          <select 
            value={selectedVoice} 
            onChange={e => setSelectedVoice(e.target.value)}
            className="hidden lg:block bg-transparent border border-white/10 rounded-xl px-5 py-2.5 text-[10px] font-black text-teal-300 focus:outline-none focus:ring-2 ring-teal-500/50 cursor-pointer uppercase tracking-widest"
          >
            {VOICES.map(v => <option key={v.id} value={v.id} className="bg-[#020617]">{v.name}</option>)}
          </select>
          <button onClick={() => setMessages([])} className="p-3 rounded-xl hover:bg-red-500/10 text-slate-500 hover:text-red-400 transition-all" title="Reset our chat">
            <svg xmlns="http://www.w3.org/2000/svg" className="w-5 h-5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5"><path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/></svg>
          </button>
        </div>
      </header>

      {/* CORE INTERFACE */}
      <main className="flex-1 flex flex-col md:flex-row overflow-hidden relative">
        
        {/* NEURAL VISUALIZER HUB */}
        <div className={`flex flex-col items-center justify-center transition-all duration-1000 shrink-0 border-r border-white/5 bg-black/20
          ${inputMode === 'voice' ? 'w-full md:w-1/2' : 'w-full md:w-[35%] blur-[4px] opacity-20 pointer-events-none'}`}>
          
          <div className="relative mb-16 group cursor-pointer" onClick={() => isListening ? stopVoice() : startVoiceLink()}>
            <div className={`absolute inset-0 bg-teal-500/10 blur-[150px] rounded-full transition-opacity duration-1000 ${isListening || isSpeaking || inputMode === 'voice' ? 'opacity-100 scale-125' : 'opacity-0'}`} />
            
            <div className={`rounded-[3rem] flex items-center justify-center glass border border-white/10 transition-all duration-700 relative z-10 
              ${inputMode === 'voice' ? 'w-72 h-72 md:w-96 md:h-96 shadow-[0_0_80px_rgba(45,212,191,0.05)]' : 'w-40 h-40'}`}>
              
              <div className={`rounded-3xl flex items-center justify-center transition-all duration-700 shadow-[0_0_60px_rgba(0,0,0,0.5)] relative overflow-hidden
                ${inputMode === 'voice' ? 'w-40 h-40 md:w-56 md:h-56' : 'w-20 h-20'}
                ${isListening ? 'bg-teal-600 shadow-[0_0_100px_rgba(45,212,191,0.4)] scale-105' : isSpeaking ? 'bg-indigo-600 shadow-[0_0_100px_rgba(99,102,241,0.3)]' : 'bg-white/5 border border-white/5'}`}>
                
                {isListening ? (
                  <StopIcon className="w-16 h-16 text-white" />
                ) : isSpeaking ? (
                  <div className="w-16 h-16 border-[6px] border-white/10 border-t-white rounded-full animate-spin" />
                ) : (
                  <MicIcon className={`w-16 h-16 transition-all duration-500 ${inputMode === 'voice' ? 'text-teal-400 animate-pulse-aura' : 'text-slate-700'}`} />
                )}
                
                {inputMode === 'voice' && !isListening && !isSpeaking && (
                   <div className="absolute bottom-6 text-[8px] font-black text-teal-400 uppercase tracking-[0.5em] animate-pulse">Ready!</div>
                )}
              </div>
            </div>
          </div>

          <div className="text-center space-y-3">
            <h2 className={`text-3xl font-black uppercase italic tracking-tighter transition-colors duration-500 ${isListening ? 'text-teal-400' : isSpeaking ? 'text-indigo-400' : 'text-slate-500'}`}>
              {isListening ? "Listening..." : isSpeaking ? "Thinking out loud..." : "Waiting for you!"}
            </h2>
            <p className="text-[10px] text-slate-600 uppercase tracking-[0.8em] font-black">Your Friendly AI Pal</p>
          </div>

          <div className="mt-16 flex gap-1.5 h-24 items-end justify-center">
            {audioLevels.map((lvl, i) => (
              <div 
                key={i} 
                className={`w-1 rounded-t-full transition-all duration-100 ${isListening ? 'bg-teal-400/80 shadow-[0_0_10px_rgba(45,212,191,0.5)]' : isSpeaking ? 'bg-indigo-400/80 shadow-[0_0_10px_rgba(99,102,241,0.5)]' : 'bg-slate-800'}`} 
                style={{ height: `${Math.max(6, lvl * 100)}%` }} 
              />
            ))}
          </div>
        </div>

        {/* CHAT FEED */}
        <div className={`flex-1 flex flex-col min-w-0 transition-all duration-700 bg-[#010414] ${inputMode === 'voice' ? 'hidden md:flex' : 'flex'}`}>
          <div ref={scrollRef} className="flex-1 overflow-y-auto p-10 md:p-16 space-y-16 no-scrollbar">
            {messages.length === 0 && (
              <div className="h-full flex flex-col items-start justify-center opacity-40 space-y-8 max-w-3xl mx-auto">
                <div className="font-mono-tech text-teal-500 font-black text-2xl tracking-tighter">/ HELLO_FRIEND...</div>
                <div className="w-24 h-[1px] bg-teal-500/30"></div>
                <p className="text-xs uppercase tracking-[0.2em] font-bold leading-relaxed max-w-lg">Hey there! I'm ready to help with any coding questions or just to chat about tech. What's on your mind?</p>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4 w-full">
                  {DEV_THREADS.map((s, i) => (
                    <button key={i} onClick={() => { setInputText(s); setInputMode('text'); }} className="text-left px-6 py-4 border border-white/5 rounded-2xl text-[10px] font-black uppercase tracking-widest hover:bg-teal-500 hover:text-black hover:border-teal-500 transition-all duration-300"> {s}</button>
                  ))}
                </div>
              </div>
            )}
            {messages.map(m => (
              <div key={m.id} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'} animate-in fade-in slide-in-from-bottom-6 duration-700`}>
                <div className={`group relative px-8 py-6 rounded-[2rem] max-w-[95%] md:max-w-[85%] text-sm leading-relaxed border ${
                  m.role === 'user' ? 'bg-teal-900/20 border-teal-500/30 text-teal-50/90 rounded-tr-none' : 'bg-white/[0.02] border-white/10 rounded-tl-none text-slate-200 shadow-3xl'
                }`}>
                  <div className="prose prose-invert prose-teal max-w-none" dangerouslySetInnerHTML={{ __html: marked.parse(m.text) }} />
                  {m.role === 'model' && !m.streaming && (
                    <button onClick={() => speakFriendlyText(m.text)} className="mt-6 pt-6 border-t border-white/5 flex items-center gap-3 text-[9px] font-black uppercase tracking-[0.4em] text-teal-400 hover:text-white transition-all">
                      <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3"><path d="M11 5 6 9H2v6h4l5 4V5z"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/></svg>
                      Read it to me!
                    </button>
                  )}
                  <div className={`absolute -top-4 text-[8px] font-black uppercase tracking-[0.5em] px-3 py-1 rounded-full ${m.role === 'user' ? 'right-0 text-teal-600 bg-teal-500/5' : 'left-0 text-slate-600 bg-white/5'}`}>
                    {m.role === 'user' ? 'You' : 'Aura'}
                  </div>
                </div>
              </div>
            ))}
            {isThinking && (
              <div className="flex justify-start">
                <div className="bg-white/[0.02] border border-white/10 px-8 py-6 rounded-[2rem] flex items-center gap-6 shadow-2xl">
                  <div className="flex gap-2.5">
                    <div className="w-2 h-2 bg-teal-500 rounded-full animate-bounce" />
                    <div className="w-2 h-2 bg-teal-500 rounded-full animate-bounce [animation-delay:0.2s]" />
                    <div className="w-2 h-2 bg-teal-500 rounded-full animate-bounce [animation-delay:0.4s]" />
                  </div>
                  <span className="text-[10px] text-slate-500 font-black uppercase tracking-[0.6em]">Just thinking...</span>
                </div>
              </div>
            )}
          </div>

          {/* DOCK COMMAND INPUT */}
          <div className={`p-8 md:p-12 border-t border-white/5 bg-black/40 backdrop-blur-3xl transition-all duration-700 
            ${inputMode === 'voice' ? 'opacity-10 pointer-events-none translate-y-8' : 'opacity-100 translate-y-0'}`}>
            <form onSubmit={e => { e.preventDefault(); executeCommand(); }} className="flex gap-5 max-w-5xl mx-auto items-center">
              <div className="relative flex-1 group">
                <span className="absolute left-8 top-1/2 -translate-y-1/2 text-teal-500 font-black text-lg group-focus-within:animate-pulse font-mono-tech">></span>
                <input 
                  ref={textInputRef}
                  type="text" 
                  value={inputText} 
                  onChange={e => setInputText(e.target.value)} 
                  placeholder="Ask me anything, friend!" 
                  className="w-full bg-white/[0.03] border border-white/10 rounded-2xl py-6 pl-14 pr-10 text-sm font-medium focus:outline-none focus:ring-1 focus:ring-teal-500 transition-all shadow-inner placeholder:text-slate-700" 
                  disabled={inputMode === 'voice' || isThinking}
                />
              </div>
              <button 
                type="submit" 
                disabled={!inputText.trim() || isThinking || inputMode === 'voice'} 
                className="bg-teal-600 hover:bg-teal-500 active:scale-95 disabled:opacity-20 p-6 rounded-2xl transition-all shadow-[0_0_30px_rgba(45,212,191,0.2)] shrink-0 flex items-center justify-center"
              >
                <SendIcon className="w-7 h-7 text-black" />
              </button>
            </form>
          </div>
        </div>
      </main>

      {/* STATUS FOOTER */}
      <footer className="py-3 px-8 flex items-center justify-between text-[8px] text-slate-700 border-t border-white/5 bg-black uppercase tracking-[0.6em] font-black shrink-0">
        <div className="flex gap-8">
          <span className="flex items-center gap-2"><div className="w-1 h-1 bg-green-500 rounded-full animate-pulse"></div> Everything's Good</span>
          <span>Fast Latency</span>
          <span className="text-teal-900 hidden md:inline">Aura v5.0 Casual Edition</span>
        </div>
        <div className="flex gap-8">
          <span>Built with Love</span>
          <span>© 2025 Neural Labs</span>
        </div>
      </footer>

      {/* GLOBAL ALERTS */}
      {error && (
        <div className="fixed top-28 left-1/2 -translate-x-1/2 bg-red-950/90 text-red-400 border border-red-500/40 px-10 py-5 rounded-2xl text-[10px] font-black uppercase tracking-[0.3em] shadow-[0_0_60px_rgba(239,68,68,0.2)] z-50 animate-in slide-in-from-top-12 flex items-center gap-5 backdrop-blur-xl">
          <svg xmlns="http://www.w3.org/2000/svg" className="w-5 h-5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3"><circle cx="12" cy="12" r="10"/><line x1="12" x2="12" y1="8" y2="12"/><line x1="12" x2="12.01" y1="16" y2="16"/></svg>
          <span>Wait a sec: {error}</span>
          <button onClick={() => setError(null)} className="ml-4 p-2 hover:bg-white/10 rounded-full transition-colors">&times;</button>
        </div>
      )}
    </div>
  );
}

const root = createRoot(document.getElementById('root')!);
root.render(<App />);
