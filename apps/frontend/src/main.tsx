import {CreatorDataProvider} from './data/CreatorData';
import React from 'react';import {createRoot} from 'react-dom/client';import App from './App';import './styles/fonts.css';import './styles/theme.css';
createRoot(document.getElementById('root')!).render(<React.StrictMode><CreatorDataProvider><App/></CreatorDataProvider></React.StrictMode>);
import './styles/signals.css';
