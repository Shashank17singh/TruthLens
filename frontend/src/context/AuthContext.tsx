import React, { createContext, useContext, useEffect, useState, useCallback, useRef } from 'react';
import { api, type AuthUser, getStoredToken, waitForBackend } from '../api/client';

interface AuthContextType {
  user: AuthUser | null;
  loading: boolean;
  login: (email: string, pass: string) => Promise<void>;
  register: (email: string, pass: string, name?: string) => Promise<void>;
  loginAsDemo: () => Promise<void>;
  logout: () => void;
  isAuthModalOpen: boolean;
  openAuthModal: () => void;
  closeAuthModal: () => void;
}

const AuthContext = createContext<AuthContextType | undefined>(undefined);

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [loading, setLoading] = useState(true);
  const [isAuthModalOpen, setIsAuthModalOpen] = useState(false);

  const fetchUser = useCallback(async () => {
    if (!getStoredToken()) {
      setUser(null);
      setLoading(false);
      return;
    }
    try {
      const u = await api.getCurrentUser();
      setUser(u);
    } catch {
      setUser(null);
      api.logout();
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchUser();
  }, [fetchUser]);

  const login = async (email: string, pass: string) => {
    await waitForBackend();
    await api.login(email, pass);
    await fetchUser();
    setIsAuthModalOpen(false);
  };

  const register = async (email: string, pass: string, name?: string) => {
    await waitForBackend();
    await api.register(email, pass, name);
    await api.login(email, pass);
    await fetchUser();
    setIsAuthModalOpen(false);
  };

  const pendingDemo = useRef<Promise<void> | null>(null);
  const loginAsDemo = useCallback(() => {
    if (!pendingDemo.current) {
      const id = crypto.randomUUID();
      const email = `demo-${id}@truthlens.ai`;
      const password = crypto.randomUUID();
      pendingDemo.current = (async () => {
        await waitForBackend();
        await api.register(email, password, 'Demo Analyst');
        await api.login(email, password);
        await fetchUser();
        setIsAuthModalOpen(false);
      })().finally(() => { pendingDemo.current = null; });
    }
    return pendingDemo.current;
  }, [fetchUser]);

  const logout = () => {
    api.logout();
    setUser(null);
  };

  return (
    <AuthContext.Provider
      value={{
        user,
        loading,
        login,
        register,
        loginAsDemo,
        logout,
        isAuthModalOpen,
        openAuthModal: () => setIsAuthModalOpen(true),
        closeAuthModal: () => setIsAuthModalOpen(false),
      }}
    >
      {children}
    </AuthContext.Provider>
  );
};

export const useAuth = (): AuthContextType => {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return context;
};
