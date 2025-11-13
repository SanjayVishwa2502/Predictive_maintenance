"""
Wavelet Features Module - Phase 2.1.2

This module implements wavelet-based feature extraction for time-series sensor data:
1. Discrete Wavelet Transform (DWT) - Multi-resolution decomposition
2. Continuous Wavelet Transform (CWT) - Time-frequency analysis
3. Wavelet Packet Decomposition (WPD) - Full tree decomposition
4. Wavelet energy and entropy features

Author: Phase 2.1.2 Feature Engineering
Date: November 12, 2025
"""

import numpy as np
import pywt
from typing import Dict, List, Optional, Tuple
from scipy import signal
import warnings
warnings.filterwarnings('ignore')


class WaveletFeatures:
    """
    Extract features using Discrete Wavelet Transform (DWT).
    
    Wavelet decomposition provides multi-resolution analysis of signals,
    separating them into approximation (low-frequency) and detail (high-frequency) components.
    
    Features extracted:
    - Energy in each decomposition level
    - Energy ratios between levels
    - Entropy of wavelet coefficients
    - Statistical features of coefficients
    """
    
    def __init__(
        self, 
        wavelet: str = 'db4', 
        level: int = 4,
        mode: str = 'symmetric'
    ):
        """
        Args:
            wavelet: Wavelet family to use (db4, db8, sym4, coif1, etc.)
            level: Number of decomposition levels
            mode: Signal extension mode ('symmetric', 'periodic', 'zero', etc.)
        """
        self.wavelet = wavelet
        self.level = level
        self.mode = mode
        self.feature_names = []
        
        # Validate wavelet
        if wavelet not in pywt.wavelist():
            raise ValueError(f"Invalid wavelet: {wavelet}. Choose from {pywt.wavelist()}")
    
    def decompose(self, data: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        Perform wavelet decomposition.
        
        Args:
            data: 1D array of sensor values
            
        Returns:
            Tuple of (approximation_coefficients, list_of_detail_coefficients)
        """
        # Perform multilevel decomposition
        coeffs = pywt.wavedec(data, self.wavelet, mode=self.mode, level=self.level)
        
        # coeffs[0] is approximation, coeffs[1:] are details (from coarse to fine)
        cA = coeffs[0]  # Approximation coefficients
        cD = coeffs[1:]  # Detail coefficients (list)
        
        return cA, cD
    
    def extract_energy_features(
        self, 
        data: np.ndarray, 
        sensor_name: str
    ) -> Dict[str, float]:
        """
        Extract energy features from wavelet coefficients.
        
        Energy = sum of squared coefficients
        
        Args:
            data: 1D array of sensor values
            sensor_name: Name of the sensor
            
        Returns:
            Dictionary of energy features
        """
        features = {}
        
        # Decompose signal
        cA, cD = self.decompose(data)
        
        # Total signal energy
        total_energy = np.sum(data**2)
        features[f'{sensor_name}_wavelet_total_energy'] = total_energy
        
        # Approximation energy (low frequency)
        approx_energy = np.sum(cA**2)
        features[f'{sensor_name}_wavelet_approx_energy'] = approx_energy
        
        # Approximation energy ratio
        if total_energy != 0:
            features[f'{sensor_name}_wavelet_approx_energy_ratio'] = approx_energy / total_energy
        else:
            features[f'{sensor_name}_wavelet_approx_energy_ratio'] = 0.0
        
        # Detail energies (high frequencies at different scales)
        detail_energies = []
        for i, detail_coeffs in enumerate(cD, 1):
            detail_energy = np.sum(detail_coeffs**2)
            detail_energies.append(detail_energy)
            features[f'{sensor_name}_wavelet_detail{i}_energy'] = detail_energy
            
            # Detail energy ratio
            if total_energy != 0:
                features[f'{sensor_name}_wavelet_detail{i}_energy_ratio'] = detail_energy / total_energy
            else:
                features[f'{sensor_name}_wavelet_detail{i}_energy_ratio'] = 0.0
        
        # Total detail energy
        total_detail_energy = np.sum(detail_energies)
        features[f'{sensor_name}_wavelet_total_detail_energy'] = total_detail_energy
        
        # Detail to approximation ratio
        if approx_energy != 0:
            features[f'{sensor_name}_wavelet_detail_to_approx_ratio'] = total_detail_energy / approx_energy
        else:
            features[f'{sensor_name}_wavelet_detail_to_approx_ratio'] = 0.0
        
        return features
    
    def extract_entropy_features(
        self, 
        data: np.ndarray, 
        sensor_name: str
    ) -> Dict[str, float]:
        """
        Extract entropy features from wavelet coefficients.
        
        Wavelet entropy measures the disorder/randomness in the signal.
        High entropy indicates more complex, irregular signals (often faults).
        
        Args:
            data: 1D array of sensor values
            sensor_name: Name of the sensor
            
        Returns:
            Dictionary of entropy features
        """
        features = {}
        
        # Decompose signal
        cA, cD = self.decompose(data)
        
        # Compute entropy for approximation
        approx_entropy = self._compute_entropy(cA)
        features[f'{sensor_name}_wavelet_approx_entropy'] = approx_entropy
        
        # Compute entropy for each detail level
        detail_entropies = []
        for i, detail_coeffs in enumerate(cD, 1):
            detail_entropy = self._compute_entropy(detail_coeffs)
            detail_entropies.append(detail_entropy)
            features[f'{sensor_name}_wavelet_detail{i}_entropy'] = detail_entropy
        
        # Total wavelet entropy (sum of all entropies)
        features[f'{sensor_name}_wavelet_total_entropy'] = approx_entropy + np.sum(detail_entropies)
        
        # Mean detail entropy
        features[f'{sensor_name}_wavelet_mean_detail_entropy'] = np.mean(detail_entropies)
        
        return features
    
    def extract_statistical_features(
        self, 
        data: np.ndarray, 
        sensor_name: str
    ) -> Dict[str, float]:
        """
        Extract statistical features from wavelet coefficients.
        
        Args:
            data: 1D array of sensor values
            sensor_name: Name of the sensor
            
        Returns:
            Dictionary of statistical features
        """
        features = {}
        
        # Decompose signal
        cA, cD = self.decompose(data)
        
        # Approximation statistics
        features[f'{sensor_name}_wavelet_approx_mean'] = np.mean(cA)
        features[f'{sensor_name}_wavelet_approx_std'] = np.std(cA)
        features[f'{sensor_name}_wavelet_approx_max'] = np.max(np.abs(cA))
        
        # Detail statistics for each level
        for i, detail_coeffs in enumerate(cD, 1):
            features[f'{sensor_name}_wavelet_detail{i}_mean'] = np.mean(detail_coeffs)
            features[f'{sensor_name}_wavelet_detail{i}_std'] = np.std(detail_coeffs)
            features[f'{sensor_name}_wavelet_detail{i}_max'] = np.max(np.abs(detail_coeffs))
        
        return features
    
    def _compute_entropy(self, coeffs: np.ndarray) -> float:
        """
        Compute Shannon entropy of wavelet coefficients.
        
        Args:
            coeffs: Wavelet coefficients
            
        Returns:
            Entropy value
        """
        # Normalize coefficients to form probability distribution
        coeffs_abs = np.abs(coeffs)
        total = np.sum(coeffs_abs)
        
        if total == 0:
            return 0.0
        
        prob = coeffs_abs / total
        
        # Remove zeros to avoid log(0)
        prob = prob[prob > 0]
        
        # Shannon entropy
        entropy = -np.sum(prob * np.log2(prob))
        
        return entropy
    
    def extract_all(
        self, 
        data: np.ndarray, 
        sensor_name: str
    ) -> Dict[str, float]:
        """
        Extract all wavelet features.
        
        Args:
            data: 1D array of sensor values
            sensor_name: Name of the sensor
            
        Returns:
            Dictionary of all wavelet features
        """
        features = {}
        features.update(self.extract_energy_features(data, sensor_name))
        features.update(self.extract_entropy_features(data, sensor_name))
        features.update(self.extract_statistical_features(data, sensor_name))
        
        self.feature_names = list(features.keys())
        return features


class ContinuousWaveletFeatures:
    """
    Extract features using Continuous Wavelet Transform (CWT).
    
    CWT provides time-frequency representation, showing how frequency content
    changes over time. Useful for detecting transient events and non-stationary signals.
    
    Features extracted:
    - Scalogram energy (time-frequency energy distribution)
    - Ridge extraction (dominant frequency tracks)
    - Time-frequency features (centroid, spread)
    """
    
    def __init__(
        self, 
        wavelet: str = 'morl', 
        scales: Optional[np.ndarray] = None,
        sampling_rate: float = 1000.0
    ):
        """
        Args:
            wavelet: Wavelet to use ('morl', 'mexh', 'gaus1', etc.)
            scales: Array of scales (if None, auto-generate)
            sampling_rate: Sampling rate in Hz
        """
        self.wavelet = wavelet
        self.sampling_rate = sampling_rate
        
        # Auto-generate scales if not provided
        if scales is None:
            self.scales = np.arange(1, 128)
        else:
            self.scales = scales
        
        self.feature_names = []
    
    def compute_cwt(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Continuous Wavelet Transform.
        
        Args:
            data: 1D array of sensor values
            
        Returns:
            Tuple of (coefficients, frequencies)
        """
        # Compute CWT
        coefficients, frequencies = pywt.cwt(data, self.scales, self.wavelet, 
                                             sampling_period=1/self.sampling_rate)
        
        return coefficients, frequencies
    
    def extract_scalogram_features(
        self, 
        data: np.ndarray, 
        sensor_name: str
    ) -> Dict[str, float]:
        """
        Extract features from scalogram (time-frequency representation).
        
        Args:
            data: 1D array of sensor values
            sensor_name: Name of the sensor
            
        Returns:
            Dictionary of scalogram features
        """
        features = {}
        
        # Compute CWT
        coefficients, frequencies = self.compute_cwt(data)
        
        # Scalogram (squared magnitude)
        scalogram = np.abs(coefficients)**2
        
        # Total scalogram energy
        total_energy = np.sum(scalogram)
        features[f'{sensor_name}_cwt_total_energy'] = total_energy
        
        # Energy distribution across scales
        scale_energies = np.sum(scalogram, axis=1)
        
        # Dominant scale (maximum energy)
        dominant_scale_idx = np.argmax(scale_energies)
        features[f'{sensor_name}_cwt_dominant_scale'] = self.scales[dominant_scale_idx]
        features[f'{sensor_name}_cwt_dominant_freq'] = frequencies[dominant_scale_idx]
        
        # Energy in different frequency bands
        # Low frequency (0-10 Hz)
        low_freq_idx = frequencies <= 10
        if np.any(low_freq_idx):
            features[f'{sensor_name}_cwt_low_freq_energy'] = np.sum(scalogram[low_freq_idx])
        else:
            features[f'{sensor_name}_cwt_low_freq_energy'] = 0.0
        
        # Mid frequency (10-100 Hz)
        mid_freq_idx = (frequencies > 10) & (frequencies <= 100)
        if np.any(mid_freq_idx):
            features[f'{sensor_name}_cwt_mid_freq_energy'] = np.sum(scalogram[mid_freq_idx])
        else:
            features[f'{sensor_name}_cwt_mid_freq_energy'] = 0.0
        
        # High frequency (100+ Hz)
        high_freq_idx = frequencies > 100
        if np.any(high_freq_idx):
            features[f'{sensor_name}_cwt_high_freq_energy'] = np.sum(scalogram[high_freq_idx])
        else:
            features[f'{sensor_name}_cwt_high_freq_energy'] = 0.0
        
        # Time-frequency centroid
        time_axis = np.arange(scalogram.shape[1])
        freq_axis = frequencies
        
        if total_energy > 0:
            # Frequency centroid (weighted mean frequency)
            freq_centroid = np.sum(scale_energies * freq_axis) / total_energy
            features[f'{sensor_name}_cwt_freq_centroid'] = freq_centroid
            
            # Time centroid (weighted mean time)
            time_energies = np.sum(scalogram, axis=0)
            time_centroid = np.sum(time_energies * time_axis) / total_energy
            features[f'{sensor_name}_cwt_time_centroid'] = time_centroid
        else:
            features[f'{sensor_name}_cwt_freq_centroid'] = 0.0
            features[f'{sensor_name}_cwt_time_centroid'] = 0.0
        
        return features
    
    def extract_all(
        self, 
        data: np.ndarray, 
        sensor_name: str
    ) -> Dict[str, float]:
        """
        Extract all CWT features.
        
        Args:
            data: 1D array of sensor values
            sensor_name: Name of the sensor
            
        Returns:
            Dictionary of all CWT features
        """
        features = self.extract_scalogram_features(data, sensor_name)
        self.feature_names = list(features.keys())
        return features


class WaveletPacketFeatures:
    """
    Extract features using Wavelet Packet Decomposition (WPD).
    
    WPD provides a complete tree decomposition, analyzing both approximation
    and detail components at each level. Offers finer frequency resolution.
    
    Features extracted:
    - Node energies across full decomposition tree
    - Entropy of packet coefficients
    - Best basis selection
    """
    
    def __init__(
        self, 
        wavelet: str = 'db4', 
        level: int = 3,
        mode: str = 'symmetric'
    ):
        """
        Args:
            wavelet: Wavelet family to use
            level: Maximum decomposition level
            mode: Signal extension mode
        """
        self.wavelet = wavelet
        self.level = level
        self.mode = mode
        self.feature_names = []
    
    def decompose(self, data: np.ndarray) -> pywt.WaveletPacket:
        """
        Perform wavelet packet decomposition.
        
        Args:
            data: 1D array of sensor values
            
        Returns:
            WaveletPacket object
        """
        wp = pywt.WaveletPacket(data, self.wavelet, mode=self.mode, maxlevel=self.level)
        return wp
    
    def extract_node_energies(
        self, 
        data: np.ndarray, 
        sensor_name: str
    ) -> Dict[str, float]:
        """
        Extract energy features from wavelet packet nodes.
        
        Args:
            data: 1D array of sensor values
            sensor_name: Name of the sensor
            
        Returns:
            Dictionary of node energy features
        """
        features = {}
        
        # Decompose signal
        wp = self.decompose(data)
        
        # Get all leaf nodes
        leaf_nodes = [node.path for node in wp.get_level(self.level, 'freq')]
        
        # Total signal energy
        total_energy = np.sum(data**2)
        features[f'{sensor_name}_wp_total_energy'] = total_energy
        
        # Extract energy from each leaf node
        node_energies = []
        for i, node_path in enumerate(leaf_nodes):
            node = wp[node_path]
            node_energy = np.sum(node.data**2)
            node_energies.append(node_energy)
            
            # Node energy
            features[f'{sensor_name}_wp_node{i}_energy'] = node_energy
            
            # Node energy ratio
            if total_energy != 0:
                features[f'{sensor_name}_wp_node{i}_energy_ratio'] = node_energy / total_energy
            else:
                features[f'{sensor_name}_wp_node{i}_energy_ratio'] = 0.0
        
        # Statistics of node energies
        features[f'{sensor_name}_wp_mean_node_energy'] = np.mean(node_energies)
        features[f'{sensor_name}_wp_std_node_energy'] = np.std(node_energies)
        features[f'{sensor_name}_wp_max_node_energy'] = np.max(node_energies)
        
        return features
    
    def extract_all(
        self, 
        data: np.ndarray, 
        sensor_name: str
    ) -> Dict[str, float]:
        """
        Extract all wavelet packet features.
        
        Args:
            data: 1D array of sensor values
            sensor_name: Name of the sensor
            
        Returns:
            Dictionary of all WP features
        """
        features = self.extract_node_energies(data, sensor_name)
        self.feature_names = list(features.keys())
        return features


# Convenience functions
def extract_dwt_features(
    data: np.ndarray,
    sensor_name: str,
    wavelet: str = 'db4',
    level: int = 4
) -> Dict[str, float]:
    """
    Quick DWT feature extraction.
    
    Args:
        data: 1D array of sensor values
        sensor_name: Name of the sensor
        wavelet: Wavelet to use
        level: Decomposition level
        
    Returns:
        Dictionary of DWT features
    """
    extractor = WaveletFeatures(wavelet=wavelet, level=level)
    return extractor.extract_all(data, sensor_name)


def extract_cwt_features(
    data: np.ndarray,
    sensor_name: str,
    wavelet: str = 'morl',
    sampling_rate: float = 1000.0
) -> Dict[str, float]:
    """
    Quick CWT feature extraction.
    
    Args:
        data: 1D array of sensor values
        sensor_name: Name of the sensor
        wavelet: Wavelet to use
        sampling_rate: Sampling rate in Hz
        
    Returns:
        Dictionary of CWT features
    """
    extractor = ContinuousWaveletFeatures(wavelet=wavelet, sampling_rate=sampling_rate)
    return extractor.extract_all(data, sensor_name)


def extract_wp_features(
    data: np.ndarray,
    sensor_name: str,
    wavelet: str = 'db4',
    level: int = 3
) -> Dict[str, float]:
    """
    Quick WP feature extraction.
    
    Args:
        data: 1D array of sensor values
        sensor_name: Name of the sensor
        wavelet: Wavelet to use
        level: Decomposition level
        
    Returns:
        Dictionary of WP features
    """
    extractor = WaveletPacketFeatures(wavelet=wavelet, level=level)
    return extractor.extract_all(data, sensor_name)


if __name__ == '__main__':
    # Example usage
    print("Wavelet Features Module - Phase 2.1.2")
    print("=" * 60)
    print("\nThis module provides wavelet-based feature extraction:")
    print("1. Discrete Wavelet Transform (DWT) - Multi-resolution")
    print("2. Continuous Wavelet Transform (CWT) - Time-frequency")
    print("3. Wavelet Packet Decomposition (WPD) - Full tree")
    print("\nSupported wavelets:")
    print(f"  {', '.join(pywt.wavelist()[:20])}...")
    print("\nUsage:")
    print("  from src.features.wavelet_features import WaveletFeatures")
    print("  extractor = WaveletFeatures(wavelet='db4', level=4)")
    print("  features = extractor.extract_all(data, sensor_name)")
