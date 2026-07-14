"""
Generative AI Models for E-Commerce Fraud Detection
Based on: Generative AI in Real-Time E-Commerce Fraud Detection: A Comparative and Ethical Analysis
"""

import numpy as np
import time
from typing import Tuple, Dict, List
import logging

# TensorFlow and Keras are heavy; import lazily to avoid blocking during
# module import.  This helps when the demo or tests import the module but
# don't immediately build/train models.
_tf = None
_keras = None
_layers = None
_Model = None
_Adam = None

def _ensure_tf():
    global _tf, _keras, _layers, _Model, _Adam
    if _tf is None:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers, Model
        from tensorflow.keras.optimizers import Adam
        _tf, _keras, _layers, _Model, _Adam = tf, keras, layers, Model, Adam
    return _tf, _keras, _layers, _Model, _Adam


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FraudGAN:
    """
    Generative Adversarial Network for synthesizing realistic fraudulent transaction data
    """
    
    def __init__(self, latent_dim=100, feature_dim=21):
        self.latent_dim = latent_dim
        self.feature_dim = feature_dim
        self.generator = None
        self.discriminator = None
        self.gan = None
        self.history = {}
        
    def build_generator(self):
        """Build generator network"""
        _, keras, layers, _, _ = _ensure_tf()
        model = keras.Sequential([
            layers.Input(shape=(self.latent_dim,)),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dense(self.feature_dim, activation='sigmoid'),  # Output normalized to [0,1]
        ], name='Generator')
        return model
    
    def build_discriminator(self):
        """Build discriminator network"""
        _, keras, layers, _, _ = _ensure_tf()
        model = keras.Sequential([
            layers.Input(shape=(self.feature_dim,)),
            layers.Dense(512, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(1, activation='sigmoid'),  # Binary classification
        ], name='Discriminator')
        return model
    
    def build(self):
        """Build complete GAN architecture"""
        _, keras, layers, Model, Adam = _ensure_tf()
        self.generator = self.build_generator()
        self.discriminator = self.build_discriminator()
        
        # Compile discriminator
        self.discriminator.compile(
            optimizer=Adam(learning_rate=0.0002, beta_1=0.5),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # Build GAN (generator + discriminator)
        self.discriminator.trainable = False
        z_input = layers.Input(shape=(self.latent_dim,))
        generated_data = self.generator(z_input)
        discriminator_output = self.discriminator(generated_data)
        
        self.gan = Model(z_input, discriminator_output, name='GAN')
        self.gan.compile(
            optimizer=Adam(learning_rate=0.0002, beta_1=0.5),
            loss='binary_crossentropy'
        )
        
        logger.info("GAN architecture built successfully")
    
    def train(self, X_train, epochs=100, batch_size=32, verbose=1):
        """
        Train the GAN model
        
        Args:
            X_train: Real fraud transaction data (normalized)
            epochs: Number of training epochs
            batch_size: Batch size
            verbose: Verbosity level
        """
        start_time = time.time()
        num_batches = len(X_train) // batch_size
        
        for epoch in range(epochs):
            d_losses = []
            g_losses = []
            
            for batch_idx in range(num_batches):
                # Get real batch
                real_data = X_train[batch_idx * batch_size:(batch_idx + 1) * batch_size]
                
                # Generate fake data
                z_noise = np.random.randn(batch_size, self.latent_dim)
                fake_data = self.generator.predict(z_noise, verbose=0)
                
                # Train discriminator
                real_labels = np.ones((batch_size, 1))
                fake_labels = np.zeros((batch_size, 1))
                
                d_loss_real = self.discriminator.train_on_batch(real_data, real_labels)
                d_loss_fake = self.discriminator.train_on_batch(fake_data, fake_labels)
                d_loss = 0.5 * np.mean([d_loss_real[0], d_loss_fake[0]])
                d_losses.append(d_loss)
                
                # Train generator
                z_noise = np.random.randn(batch_size, self.latent_dim)
                g_loss = self.gan.train_on_batch(z_noise, np.ones((batch_size, 1)))
                g_losses.append(g_loss)
            
            avg_d_loss = np.mean(d_losses)
            avg_g_loss = np.mean(g_losses)
            
            if verbose and (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch + 1}/{epochs} - D Loss: {avg_d_loss:.4f}, G Loss: {avg_g_loss:.4f}")
            
            self.history[epoch] = {'d_loss': avg_d_loss, 'g_loss': avg_g_loss}
        
        training_time = time.time() - start_time
        logger.info(f"GAN training completed in {training_time:.2f} seconds")
    
    def generate_synthetic_fraud_data(self, num_samples=1000):
        """Generate synthetic fraudulent transaction data"""
        z_noise = np.random.randn(num_samples, self.latent_dim)
        synthetic_data = self.generator.predict(z_noise, verbose=0)
        return synthetic_data


class FraudVAE:
    """
    Variational Autoencoder for detecting complex fraud patterns and anomalies
    """
    
    def __init__(self, latent_dim=20, feature_dim=21):
        self.latent_dim = latent_dim
        self.feature_dim = feature_dim
        self.encoder = None
        self.decoder = None
        self.vae = None
        self.history = {}
        
    def build_encoder(self):
        """Build encoder network"""
        _, keras, layers, Model, _ = _ensure_tf()
        inputs = layers.Input(shape=(self.feature_dim,))
        x = layers.Dense(512, activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dense(128, activation='relu')(x)
        
        z_mean = layers.Dense(self.latent_dim, name='z_mean')(x)
        z_log_sigma = layers.Dense(self.latent_dim, name='z_log_sigma')(x)
        
        model = Model(inputs, [z_mean, z_log_sigma], name='Encoder')
        return model
    
    def build_decoder(self):
        """Build decoder network"""
        _, keras, layers, Model, _ = _ensure_tf()
        latent_inputs = layers.Input(shape=(self.latent_dim,))
        x = layers.Dense(128, activation='relu')(latent_inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dense(512, activation='relu')(x)
        outputs = layers.Dense(self.feature_dim, activation='sigmoid')(x)
        
        model = Model(latent_inputs, outputs, name='Decoder')
        return model
    
    def build(self):
        """Build complete VAE architecture"""
        _, keras, layers, Model, Adam = _ensure_tf()
        self.encoder = self.build_encoder()
        self.decoder = self.build_decoder()
        
        # Build VAE
        inputs = layers.Input(shape=(self.feature_dim,))
        z_mean, z_log_sigma = self.encoder(inputs)
        
        # Sampling layer
        def sampling(args):
            tf, _, _, _, _ = _ensure_tf()
            z_mean, z_log_sigma = args
            batch = tf.shape(z_mean)[0]
            dim = tf.shape(z_mean)[1]
            epsilon = tf.random.normal(shape=(batch, dim))
            return z_mean + tf.exp(0.5 * z_log_sigma) * epsilon
        
        z = layers.Lambda(sampling, name='z')([z_mean, z_log_sigma])
        outputs = self.decoder(z)
        
        self.vae = Model(inputs, outputs, name='VAE')
        
        # VAE loss
        def vae_loss(inputs, outputs):
            tf, _, _, _, _ = _ensure_tf()
            # Reconstruction loss
            reconstruction_loss = keras.losses.binary_crossentropy(inputs, outputs)
            reconstruction_loss *= self.feature_dim
            
            # KL divergence loss
            kl_loss = 1 + z_log_sigma - tf.square(z_mean) - tf.exp(z_log_sigma)
            kl_loss = tf.reduce_sum(kl_loss, axis=-1)
            kl_loss *= -0.5
            
            total_loss = tf.reduce_mean(reconstruction_loss + kl_loss)
            return total_loss
        
        self.vae.add_loss(vae_loss(inputs, outputs))
        self.vae.compile(optimizer=Adam(learning_rate=0.001))
        
        logger.info("VAE architecture built successfully")
    
    def train(self, X_train, epochs=100, batch_size=32, verbose=1):
        """
        Train the VAE model
        
        Args:
            X_train: Training data (normalized)
            epochs: Number of training epochs
            batch_size: Batch size
            verbose: Verbosity level
        """
        start_time = time.time()
        
        history = self.vae.fit(
            X_train, X_train,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
            shuffle=True
        )
        
        training_time = time.time() - start_time
        self.history = history.history
        logger.info(f"VAE training completed in {training_time:.2f} seconds")
    
    def detect_anomalies(self, X, threshold=0.05):
        """
        Detect anomalies using reconstruction error
        
        Args:
            X: Input data
            threshold: Reconstruction error threshold
            
        Returns:
            Anomaly scores and predictions
        """
        reconstructed = self.vae.predict(X, verbose=0)
        reconstruction_error = np.mean(np.abs(X - reconstructed), axis=1)
        predictions = (reconstruction_error > threshold).astype(int)
        
        return reconstruction_error, predictions
    
    def encode(self, X):
        """Encode data to latent space"""
        z_mean, _ = self.encoder.predict(X, verbose=0)
        return z_mean


class HybridGANVAE:
    """
    Hybrid model combining GAN (for data synthesis) and VAE (for anomaly detection)
    Achieves higher accuracy and adaptability
    """
    
    def __init__(self, latent_dim_gan=100, latent_dim_vae=20, feature_dim=21):
        self.gan = FraudGAN(latent_dim=latent_dim_gan, feature_dim=feature_dim)
        self.vae = FraudVAE(latent_dim=latent_dim_vae, feature_dim=feature_dim)
        self.classifier = None
        self.feature_dim = feature_dim
        
    def build(self):
        """Build both GAN and VAE"""
        self.gan.build()
        self.vae.build()
        logger.info("Hybrid GAN-VAE model built successfully")
    
    def train(self, X_real_fraud, epochs_gan=100, epochs_vae=100, batch_size=32):
        """
        Train both GAN and VAE on fraud data
        
        Args:
            X_real_fraud: Real fraud transaction data
            epochs_gan: GAN training epochs
            epochs_vae: VAE training epochs
            batch_size: Batch size
        """
        logger.info("Training Hybrid GAN-VAE model...")
        
        # Train GAN
        logger.info("Training GAN component...")
        self.gan.train(X_real_fraud, epochs=epochs_gan, batch_size=batch_size, verbose=0)
        
        # Train VAE
        logger.info("Training VAE component...")
        self.vae.train(X_real_fraud, epochs=epochs_vae, batch_size=batch_size, verbose=0)
        
        logger.info("Hybrid model training completed")
    
    def get_synthetic_fraud_data(self, num_samples=1000):
        """Generate synthetic fraud data using GAN"""
        return self.gan.generate_synthetic_fraud_data(num_samples)
    
    def detect_anomalies(self, X, threshold=0.05):
        """Detect anomalies using VAE"""
        return self.vae.detect_anomalies(X, threshold)
    
    def set_classifier(self, classifier):
        """Set the classifier model (Random Forest, XGBoost, etc.)"""
        self.classifier = classifier
    
    def predict(self, X):
        """Make fraud predictions using classifier"""
        if self.classifier is None:
            raise ValueError("Classifier not set. Use set_classifier() first.")
        return self.classifier.predict(X)
    
    def predict_proba(self, X):
        """Get probability predictions"""
        if self.classifier is None:
            raise ValueError("Classifier not set. Use set_classifier() first.")
        return self.classifier.predict_proba(X)


class ModelEnsemble:
    """
    Ensemble of GAN, VAE, and Hybrid models for robust fraud detection
    """
    
    def __init__(self, feature_dim=21):
        self.gan = FraudGAN(latent_dim=100, feature_dim=feature_dim)
        self.vae = FraudVAE(latent_dim=20, feature_dim=feature_dim)
        self.hybrid = HybridGANVAE(latent_dim_gan=100, latent_dim_vae=20, feature_dim=feature_dim)
        self.models_trained = False
        
    def build_all(self):
        """Build all models"""
        self.gan.build()
        self.vae.build()
        self.hybrid.build()
        
    def train_all(self, X_real_fraud, epochs_gan=100, epochs_vae=100, batch_size=32):
        """Train all models"""
        self.build_all()
        
        # Train individual models
        self.gan.train(X_real_fraud, epochs=epochs_gan, batch_size=batch_size, verbose=0)
        self.vae.train(X_real_fraud, epochs=epochs_vae, batch_size=batch_size, verbose=0)
        self.hybrid.train(X_real_fraud, epochs_gan=epochs_gan, epochs_vae=epochs_vae, batch_size=batch_size)
        
        self.models_trained = True
        logger.info("All models trained successfully")
    
    def get_synthetic_data(self, num_samples=1000):
        """Generate synthetic data from all models"""
        if not self.models_trained:
            raise ValueError("Models not trained yet")
        
        return {
            'gan': self.gan.generate_synthetic_fraud_data(num_samples),
            'hybrid': self.hybrid.get_synthetic_fraud_data(num_samples)
        }
    
    def save_models(self, save_path='./fraud_models/'):
        """Save all trained models"""
        import os
        os.makedirs(save_path, exist_ok=True)
        
        if self.gan.generator:
            self.gan.generator.save(f"{save_path}gan_generator.h5")
            self.gan.discriminator.save(f"{save_path}gan_discriminator.h5")
        
        if self.vae.vae:
            self.vae.vae.save(f"{save_path}vae.h5")
        
        if self.hybrid.vae.vae:
            self.hybrid.vae.vae.save(f"{save_path}hybrid_vae.h5")
        
        logger.info(f"Models saved to {save_path}")
    
    def load_models(self, load_path='./fraud_models/'):
        """Load trained models"""
        try:
            self.gan.generator = keras.models.load_model(f"{load_path}gan_generator.h5")
            self.gan.discriminator = keras.models.load_model(f"{load_path}gan_discriminator.h5")
            self.vae.vae = keras.models.load_model(f"{load_path}vae.h5")
            self.hybrid.vae.vae = keras.models.load_model(f"{load_path}hybrid_vae.h5")
            self.models_trained = True
            logger.info(f"Models loaded from {load_path}")
        except Exception as e:
            logger.error(f"Error loading models: {e}")
