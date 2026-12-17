package ma.enset.nn;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.context.ConfigurableApplicationContext;
import org.springframework.context.annotation.EnableAspectJAutoProxy;

/**
 * Point d'entrée de l'application Spring Boot.
 * Les aspects de journalisation et de sécurité sont activés par @EnableAspectJAutoProxy.
 */
@SpringBootApplication
@EnableAspectJAutoProxy(proxyTargetClass = true)
public class NeuralNetworkApplication {

    public static void main(String[] args) {
        try (ConfigurableApplicationContext context =
                     SpringApplication.run(NeuralNetworkApplication.class, args)) {
            context.getBean(DemoRunner.class).runDemo();
        }
    }
}
