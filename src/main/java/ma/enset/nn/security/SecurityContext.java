package ma.enset.nn.security;

import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.Set;

/**
 * Contexte de sécurité stocké par thread : identité de l'utilisateur courant et ses rôles.
 */
public final class SecurityContext {

    private static final ThreadLocal<User> CURRENT_USER = new ThreadLocal<>();

    private SecurityContext() {
    }

    public static void login(String username, String... roles) {
        if (username == null || username.isBlank()) {
            throw new IllegalArgumentException("Le nom d'utilisateur ne peut pas être vide");
        }
        Set<String> grantedRoles = new LinkedHashSet<>();
        if (roles != null) {
            for (String role : roles) {
                if (role != null && !role.isBlank()) {
                    grantedRoles.add(role);
                }
            }
        }
        CURRENT_USER.set(new User(username, Collections.unmodifiableSet(grantedRoles)));
    }

    public static void logout() {
        CURRENT_USER.remove();
    }

    public static boolean isAuthenticated() {
        return CURRENT_USER.get() != null;
    }

    public static String currentUsername() {
        User user = CURRENT_USER.get();
        return user == null ? null : user.username();
    }

    public static Set<String> currentRoles() {
        User user = CURRENT_USER.get();
        return user == null ? Set.of() : user.roles();
    }

    public static boolean hasRole(String role) {
        return role != null && currentRoles().contains(role);
    }

    private record User(String username, Set<String> roles) {
    }
}
