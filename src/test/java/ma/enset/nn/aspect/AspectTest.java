package ma.enset.nn.aspect;

import ch.qos.logback.classic.Level;
import ch.qos.logback.classic.spi.ILoggingEvent;
import ch.qos.logback.core.read.ListAppender;
import ma.enset.nn.activation.IdentityActivation;
import ma.enset.nn.activation.SigmoidActivation;
import ma.enset.nn.activation.SoftmaxActivation;
import ma.enset.nn.core.NeuralNetwork;
import ma.enset.nn.core.NeuralNetworkBuilder;
import ma.enset.nn.core.TrainingSample;
import ma.enset.nn.security.SecurityContext;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.slf4j.LoggerFactory;
import org.springframework.aop.aspectj.annotation.AspectJProxyFactory;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class AspectTest {

    @AfterEach
    void tearDown() {
        SecurityContext.logout();
    }

    private NeuralNetwork buildNetwork() {
        return new NeuralNetworkBuilder()
                .name("test-network")
                .seed(7L)
                .inputLayer("Entree", 2, new IdentityActivation())
                .hiddenLayer("Cachee", 2, new SigmoidActivation())
                .outputLayer("Sortie", 2, new SoftmaxActivation())
                .build();
    }

    private List<TrainingSample> dataset() {
        return List.of(
                new TrainingSample(new double[]{0, 0}, new double[]{1, 0}),
                new TrainingSample(new double[]{0, 1}, new double[]{0, 1}),
                new TrainingSample(new double[]{1, 0}, new double[]{0, 1}),
                new TrainingSample(new double[]{1, 1}, new double[]{0, 1})
        );
    }

    private NeuralNetwork securedProxy(NeuralNetwork target) {
        AspectJProxyFactory factory = new AspectJProxyFactory(target);
        factory.setProxyTargetClass(true);
        factory.addAspect(new SecurityAspect());
        return factory.getProxy();
    }

    private ch.qos.logback.classic.Logger logbackLogger() {
        return (ch.qos.logback.classic.Logger) LoggerFactory.getLogger(LoggingAspect.class);
    }

    @Test
    void securityAspectShouldEnforceAuthenticationAndRoles() {
        NeuralNetwork proxy = securedProxy(buildNetwork());

        // Aucun utilisateur authentifié : accès refusé avant même la logique métier.
        assertThrows(SecurityException.class, () -> proxy.predict(new double[]{0, 0, 1}));

        // Rôle USER : l'appel passe la sécurité mais échoue sur l'état Construction.
        SecurityContext.login("user", "USER");
        assertThrows(IllegalStateException.class, () -> proxy.predict(new double[]{0, 0, 1}));
        // Rôle ADMIN requis pour train().
        assertThrows(SecurityException.class, () -> proxy.train(dataset(), 10, 0.1));

        SecurityContext.login("admin", "USER", "ADMIN");
        assertDoesNotThrow(() -> proxy.fit());
        assertEquals("Training", proxy.getStateName());
        assertDoesNotThrow(() -> proxy.train(dataset(), 2000, 0.3));
        assertEquals("Trained", proxy.getStateName());
        double[] prediction = proxy.predict(new double[]{1, 1});
        assertEquals(1, prediction[1] > prediction[0] ? 1 : 0);

        SecurityContext.logout();
        assertThrows(SecurityException.class, () -> proxy.predict(new double[]{1, 1}));
    }

    @Test
    void loggingAspectShouldLogApplicationMethodsAtInfoAndExceptionsAtWarn() {
        ch.qos.logback.classic.Logger logger = logbackLogger();
        ListAppender<ILoggingEvent> appender = new ListAppender<>();
        appender.start();
        logger.addAppender(appender);
        logger.setLevel(Level.INFO);

        try {
            AspectJProxyFactory factory = new AspectJProxyFactory(buildNetwork());
            factory.setProxyTargetClass(true);
            factory.addAspect(new LoggingAspect());
            NeuralNetwork proxy = factory.getProxy();

            assertEquals("test-network", proxy.getName());
            assertTrue(appender.list.stream().anyMatch(event ->
                    event.getLevel() == Level.INFO
                            && event.getFormattedMessage().contains("-> NeuralNetwork.getName()")));
            assertTrue(appender.list.stream().anyMatch(event ->
                    event.getLevel() == Level.INFO
                            && event.getFormattedMessage().contains("<- NeuralNetwork.getName = test-network")));

            assertThrows(IllegalStateException.class, () -> proxy.predict(new double[]{0, 0, 1}));
            assertTrue(appender.list.stream().anyMatch(event ->
                    event.getLevel() == Level.WARN
                            && event.getFormattedMessage().contains("NeuralNetwork.predict")
                            && event.getFormattedMessage().contains("IllegalStateException")));
        } finally {
            logger.detachAppender(appender);
            appender.stop();
            logger.setLevel(null);
        }
    }

    @Test
    void loggingAspectShouldLogHighFrequencyActivationMethodsAtDebug() {
        ch.qos.logback.classic.Logger logger = logbackLogger();
        ListAppender<ILoggingEvent> appender = new ListAppender<>();
        appender.start();
        logger.addAppender(appender);
        logger.setLevel(Level.INFO);

        try {
            AspectJProxyFactory factory = new AspectJProxyFactory(new SigmoidActivation());
            factory.setProxyTargetClass(true);
            factory.addAspect(new LoggingAspect());
            ma.enset.nn.activation.ActivationFunction proxy = factory.getProxy();

            assertEquals(0.5, proxy.apply(0.0), 1e-9);
            // Le niveau DEBUG est masqué lorsque le logger est au niveau INFO.
            assertTrue(appender.list.isEmpty());

            logger.setLevel(Level.DEBUG);
            assertEquals(1.0 / (1.0 + Math.exp(-1.0)), proxy.apply(1.0), 1e-9);
            assertTrue(appender.list.stream().anyMatch(event ->
                    event.getLevel() == Level.DEBUG
                            && event.getFormattedMessage().contains("-> SigmoidActivation.apply(1.0)")));
            assertTrue(appender.list.stream().anyMatch(event ->
                    event.getLevel() == Level.DEBUG
                            && event.getFormattedMessage().contains("<- SigmoidActivation.apply = 0.7310585786300049")));
        } finally {
            logger.detachAppender(appender);
            appender.stop();
            logger.setLevel(null);
        }
    }
}
